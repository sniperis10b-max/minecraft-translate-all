"""이름을 NLLB 의 웹 문서가 풍부한 언어로 한 번씩 번역하고 한국어로 되돌립니다."""
import glob, json, os, random, re, subprocess, sys, time, urllib.request
import ctranslate2
from transformers import AutoTokenizer

URL = "https://raw.githubusercontent.com/InventivetalentDev/minecraft-assets/26.4.1/assets/minecraft/lang/ko_kr.json"
GROUPS = """item block entity enchantment effect biome advancements subtitles death painting jukebox_song music trim_pattern
trim_material filled_map stat attribute container itemGroup color tutorial instrument upgrade""".split()
HOLD = re.compile(r"(%(?:\d+\$)?[sd]|%%|§.|\n)")  # 게임이 채우는 자리, 색 코드, 줄바꿈
JOSA = re.compile(r"^(이\(가\)|은\(는\)|을\(를\)|와\(과\)|\(으\)로)\s*")
NAME = re.compile(r"^(item|block|entity|enchantment|effect|biome)\.minecraft\.[a-z0-9_]+$")
CHECK = {5, 10, 25, 50, 75, 100, 125, 150, 175}
STOP = int(os.environ.get("STOP", 999))
# 성경 위주로 학습된 희귀 언어를 빼고, 웹 문서가 풍부한 언어만 거칩니다.
WEB = set("""afr als arb ast azj bel ben bos bul cat ces cym dan deu ell epo est eus fin fra gle glg guj heb hin hrv hun hye
ind isl ita jpn kan kat kaz lit ltz lvs mal mar mkd mlt nld nno nob npi pan pes pol por ron rus sin slk slv spa srp swe swh
tam tel tgl tha tur ukr urd uzn vie zho zsm""".split())
LIMIT = 5.1 * 3600
start = time.time()

src = json.loads(urllib.request.urlopen(URL, timeout=60).read())


def pieces(text):
    """보호할 자리를 빼고 번역할 글 조각만 돌려줍니다."""
    return [y for x in HOLD.split(text) if not HOLD.fullmatch(x)
            for y in [JOSA.sub("", x.strip()).strip()] if re.search("[가-힣A-Za-z]", y)]


full = [v for k, v in src.items() if NAME.match(k) and "%" not in v and v.strip()]
rest = [v for k, v in src.items() if k.split(".")[0] in GROUPS and not (NAME.match(k) and "%" not in v)]
names = list(dict.fromkeys(full + [p for v in rest for p in pieces(v)]))
KIND, SHARD, SHARDS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
names = names[SHARD::SHARDS]
HF = {"m2m": "facebook/m2m100_418M", "nllb": "facebook/nllb-200-distilled-600M"}[KIND]
tok = AutoTokenizer.from_pretrained(HF)
if KIND == "m2m":
    KO, EN = "ko", "en"
    codes = sorted(tok.lang_code_to_token)
    pre_tok = tok.lang_code_to_token.get
else:
    from transformers.models.nllb.tokenization_nllb import FAIRSEQ_LANGUAGE_CODES
    KO, EN = "kor_Hang", "eng_Latn"
    codes = sorted({c[:3]: c for c in sorted(FAIRSEQ_LANGUAGE_CODES, reverse=True)}.values())  # 언어마다 문자 하나
    pre_tok = str
tr = ctranslate2.Translator("model", device="cpu", compute_type="int8", intra_threads=os.cpu_count())


def translate(texts, s, t):
    """후보 4개 중 다른 이름과 겹치지 않는 가장 점수 높은 번역을 고릅니다."""
    tok.src_lang = s
    toks = [tok.convert_ids_to_tokens(tok(x, truncation=True, max_length=60).input_ids) for x in texts]
    res = tr.translate_batch(toks, target_prefix=[[pre_tok(t)]] * len(toks), beam_size=4, num_hypotheses=4,
                             return_scores=True, max_batch_size=2048, batch_type="tokens",
                             max_decoding_length=24, repetition_penalty=1.2, no_repeat_ngram_size=3)
    out, used = [None] * len(texts), set()
    for i in sorted(range(len(texts)), key=lambda i: -res[i].scores[0]):
        c = [tok.decode(tok.convert_tokens_to_ids(h[1:]), skip_special_tokens=True).strip() for h in res[i].hypotheses]
        c = [x for x in c if re.search(r"\w", x)]
        if t == KO:
            c = [x for x in c if re.search("[가-힣]", x)] or c
        c = c or [texts[i]]
        out[i] = next((x for x in c if x.lower() not in used), c[0])
        used.add(out[i].lower())
    return out


def save(step, cur, route, final=False):
    ko = translate(cur, route[step - 1], KO)
    os.makedirs(f"out/web/{SHARD}", exist_ok=True)
    json.dump({"step": step, "route": route[:step] + [KO], "final": final, "minutes": round((time.time() - start) / 60, 1),
               "src": names, "cur": cur, "names": dict(zip(names, ko))}, open(f"out/web/{SHARD}/ko_{step:03d}.json", "w"), ensure_ascii=False, indent=0)
    for c in (["git", "add", "out"], ["git", "commit", "-qm", f"{KIND} {SHARD} step {step}"]):
        subprocess.run(c, check=True)
    for _ in range(20):
        subprocess.run(["git", "pull", "-q", "--rebase"])
        if subprocess.run(["git", "push", "-q"]).returncode == 0:
            break
        time.sleep(random.uniform(2, 8))


route = [c for c in codes if c[:3] in WEB]
assert len(route) == len(WEB), WEB - {c[:3] for c in route}
random.Random(100).shuffle(route)
route = ([EN] + route)[:STOP]
print(len(names), "names", len(route), "languages", flush=True)
cur, prev, done = names, KO, 0
for f in sorted(glob.glob(f"out/web/{SHARD}/ko_*.json")):  # 끊겼으면 이어서
    d = json.load(open(f))
    if d["src"] == names and d["route"][:-1] == route[:d["step"]]:
        cur, done, prev = d["cur"], d["step"], route[d["step"] - 1]
for i, t in enumerate(route, 1):
    if i <= done:
        continue
    cur = translate(cur, prev, t)
    prev = t
    print(i, t, round(time.time() - start), len(set(cur)), cur[:3], flush=True)
    last = i == len(route) or time.time() - start > LIMIT
    if last or i in CHECK:
        save(i, cur, route, last)
    if last:
        break
