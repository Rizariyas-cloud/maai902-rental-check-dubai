"""
Rental Check Dubai: demo-only launcher (MAAI902, Risa Fathima).
Starts the website from files you already have, without rerunning the experiments.

It needs, in one folder (or attached as Kaggle inputs):
  maai902_part1_outputs.zip   (from Part 1)  -> bayut_clean.csv
  maai902_part2_outputs.zip   (from Part 2)  -> results, thresholds, translations, sample split
  your 3 official .txt pages  (line 1 URL, line 2 date, then text)

Kaggle:  new notebook, Internet On, attach the three items with Add Input, paste this file in one cell, run.
Mac:     python3 demo_app.py "/path/to/folder"   (opens in your browser)
"""
import os, re, sys, json, zipfile, glob, html
import numpy as np
import pandas as pd

ON_KAGGLE = os.path.exists("/kaggle/input")
ON_COLAB = "google.colab" in sys.modules
SHARE = ON_KAGGLE or ON_COLAB                       # public link on Kaggle/Colab, local browser on a Mac
if ON_KAGGLE:
    INPUT_ROOT = "/kaggle/input"
elif len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):
    INPUT_ROOT = sys.argv[1]
else:
    INPUT_ROOT = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
DATA_DIR = os.path.join("/kaggle/working" if ON_KAGGLE else os.path.expanduser("~"), "maai902_demo_data")
os.makedirs(DATA_DIR, exist_ok=True)

def find_input_files(pattern_end, root=None):
    hits = []
    for r, _, fs in os.walk(root or INPUT_ROOT):
        if os.path.abspath(r).startswith(os.path.abspath(DATA_DIR)) and root is None:
            continue
        for fn in fs:
            if fn.lower().endswith(pattern_end):
                hits.append(os.path.join(r, fn))
    return sorted(hits)

# 1) unpack the two output zips into DATA_DIR and locate every file we need
for z in find_input_files(".zip"):
    try:
        with zipfile.ZipFile(z) as zz:
            zz.extractall(DATA_DIR)
    except zipfile.BadZipFile:
        pass
def need(name):
    hits = find_input_files(name, DATA_DIR) + find_input_files(name)
    if not hits:
        raise FileNotFoundError(f"{name} not found. Put the Part 1 and Part 2 zips in {INPUT_ROOT}.")
    return hits[0]

df = pd.read_csv(need("bayut_clean.csv")); df["externalID"] = df["externalID"].astype(str)
furn_col = next((c for c in df.columns if "furnish" in c.lower()), None)
res = pd.read_csv(need("results_duplicate_detection_test.csv"))
thr_txt = res[(res["model"] == "Multilingual-E5") & (res["subset"] == "all")]["thresholds"].iloc[0]   # "EN-AR 0.858 / EN-EN 0.937"
nums = [float(x) for x in re.findall(r"\d+\.\d+", thr_txt)]
THRESH = {("Multilingual-E5", "EN-AR"): nums[0], ("Multilingual-E5", "EN-EN"): nums[1]}
sweep = pd.read_csv(need("rag_threshold_sweep.csv"))
TAU = float(sweep.sort_values(["balanced", "tau"], ascending=[False, True]).iloc[0]["tau"])
split = pd.read_csv(need("sample_split.csv"), dtype={"externalID": str})
tr = pd.read_csv(need("translations_en_ar.csv"), dtype={"externalID": str})
sample = split.merge(df, on="externalID", how="left").merge(tr[["externalID", "anchor_en", "anchor_ar"]], on="externalID", how="left")
COLLECTED_NOTE = "on 28 October 2026"          # the first 600-listing run
try:
    _dates = json.load(open(need("cleaning_report.json"))).get("collection", {}).get("collection_dates")
    if _dates:
        COLLECTED_NOTE = "on " + " and ".join(_dates)   # set by the all-in-one notebook
except Exception:
    pass
print(f"Loaded {len(df)} listings | E5 thresholds {THRESH} | RAG threshold {TAU}")

# 2) the one model the website needs
from sentence_transformers import SentenceTransformer
EMB_MODELS = {"Multilingual-E5": ("intfloat/multilingual-e5-base", "query: ")}
loaded = {"Multilingual-E5": SentenceTransformer("intfloat/multilingual-e5-base")}
_emb_cache = {}
def embed(model_name, texts, batch_size=32):
    prefix = EMB_MODELS[model_name][1]
    todo = [t for t in dict.fromkeys(texts) if (model_name, t) not in _emb_cache]
    if todo:
        vecs = loaded[model_name].encode([prefix + t for t in todo], batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True)
        for t, v in zip(todo, vecs):
            _emb_cache[(model_name, t)] = v
    return np.vstack([_emb_cache[(model_name, t)] for t in texts])
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

# 3) rules, search, duplicate check (same code as the notebook)
WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
ROOM_RE = re.compile(r"\b(\d|one|two|three|four|five|six)[\s\-]*(?:bed(?:room)?s?|br|bhk|b/r|bdr)\b", re.I)
STUDIO_RE = re.compile(r"\bstudio\b", re.I)

def rooms_from_text(text):
    """First bedroom count mentioned in the text, or None. Studio = 0."""
    if not isinstance(text, str):
        return None, ""
    hits = []
    for m in ROOM_RE.finditer(text):
        v = m.group(1).lower()
        hits.append((m.start(), int(v) if v.isdigit() else WORDNUM[v], m.group(0)))
    m = STUDIO_RE.search(text)
    if m:
        hits.append((m.start(), 0, m.group(0)))
    if not hits:
        return None, ""
    pos, val, span = min(hits)
    return val, text[max(0, pos - 60): pos + 60]

def furnishing_from_text(text):
    if not isinstance(text, str):
        return None, ""
    for label, pat in [("unfurnished", r"\bun[\s\-]?furnished\b|\bnot furnished\b"), ("semi-furnished", r"\bsemi[\s\-]?furnished\b"),
                       ("furnished", r"\b(?:fully[\s\-]+)?furnished\b")]:
        m = re.search(pat, text, re.I)
        if m:
            return label, text[max(0, m.start() - 60): m.start() + 60]
    return None, ""

def norm_furnishing(v):
    v = str(v).lower()
    if "unfurnish" in v: return "unfurnished"
    if "semi" in v: return "semi-furnished"
    if "furnish" in v: return "furnished"
    return None

def check_listing(title, desc, rooms_field, furnishing_field):
    """Returns a list of warnings (dicts) for one listing."""
    out = []
    for where, text in [("title", title), ("description", desc)]:
        r, ev = rooms_from_text(text)
        if r is not None and pd.notna(rooms_field) and int(r) != int(rooms_field):
            out.append({"check": f"bedrooms ({where})", "field": int(rooms_field), "text": r, "evidence": ev})
    f_text, ev = furnishing_from_text(desc)
    f_field = norm_furnishing(furnishing_field)
    if f_text and f_field and f_text != f_field:
        out.append({"check": "furnishing (description)", "field": f_field, "text": f_text, "evidence": ev})
    return out



def within(a, b, tol=0.10):
    if pd.isna(a) or pd.isna(b):
        return True          # a missing value cannot clear a pair, so we keep the flag
    return abs(a - b) <= tol * max(abs(a), abs(b), 1e-9)


E5_THR = {"EN-AR": THRESH[("Multilingual-E5", "EN-AR")], "EN-EN": THRESH[("Multilingual-E5", "EN-EN")]}
listing_vecs = embed("Multilingual-E5", df["description"].tolist())
AREAS = sorted(df["neighbourhood"].dropna().unique(), key=len, reverse=True) if "neighbourhood" in df else []
NUMWORD = {"studio": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}

def parse_query(q):
    ql = q.lower(); f = {}
    m = re.search(r"\b(\d|one|two|three|four|five)[\s\-]*(?:bed(?:room)?s?|br|bhk)\b", ql)
    if "studio" in ql: f["rooms"] = 0
    elif m: f["rooms"] = int(m.group(1)) if m.group(1).isdigit() else NUMWORD[m.group(1)]
    if re.search(r"\bun[\s\-]?furnished\b", ql): f["furnishing"] = "unfurnished"
    elif re.search(r"\bsemi[\s\-]?furnished\b", ql): f["furnishing"] = "semi-furnished"
    elif re.search(r"\bfurnished\b", ql): f["furnishing"] = "furnished"
    m = re.search(r"(?:under|below|less than|max(?:imum)?|up to|budget|<)\s*(?:aed\s*)?(\d+(?:[.,]\d+)?)\s*(k|thousand)?", ql)
    if m:
        v = float(m.group(1).replace(",", "")) * (1000 if m.group(2) else 1)
        monthly = bool(re.search(r"\b(?:per\s+month|a\s+month|monthly|/\s*month|pm|p\.m\.)\b", ql))
        f["max_yearly_aed"] = v * 12 if monthly else v
        f["price_note"] = "monthly budget converted to yearly (x12)" if monthly else "treated as yearly rent"
    for a in AREAS:
        abbr = re.findall(r"\(([^)]+)\)", a)
        names = [re.sub(r"\s*\([^)]*\)", "", a).lower()] + [x.lower() for x in abbr]
        if any(re.search(r"\b" + re.escape(n) + r"\b", ql) for n in names if n):
            f["area"] = a; break
    return f

def search(q, k=10):
    f = parse_query(q); m = pd.Series(True, index=df.index)
    if "rooms" in f: m &= df["rooms"] == f["rooms"]
    if "furnishing" in f and furn_col: m &= df[furn_col].map(norm_furnishing) == f["furnishing"]
    if "max_yearly_aed" in f: m &= df["price_yearly_aed"] <= f["max_yearly_aed"]
    if "area" in f: m &= df["neighbourhood"] == f["area"]
    sub = df[m].copy()
    if len(sub):
        qv = E5.encode(["query: " + q], normalize_embeddings=True)[0]
        sub["relevance"] = (listing_vecs[sub.index.values] @ qv).round(3)
        sub = sub.sort_values("relevance", ascending=False).head(k)
    cols = [c for c in ["externalID", "neighbourhood", "rooms", "price_yearly_aed", furn_col, "area_sqft", "relevance", "url"] if c and c in sub]
    return f, sub[cols]

def duplicate_check(text, rooms=None, price_yearly=None, area_sqft=None, k=5):
    qv = embed("Multilingual-E5", [text])[0]
    sims = listing_vecs @ qv
    top = np.argsort(-sims)[:k]
    out = df.iloc[top][[c for c in ["externalID", "neighbourhood", "rooms", "price_yearly_aed", "area_sqft", "url"] if c in df]].copy()
    out["similarity"] = sims[top].round(3)
    lang = "EN-AR" if re.search(r"[\u0600-\u06ff]", text) else "EN-EN"   # Arabic input uses the cross-lingual threshold
    out["text_flag"] = out["similarity"] >= E5_THR[lang]
    if rooms is not None:
        out["fields_match"] = [(r == rooms) and within(p, price_yearly) and within(a, area_sqft)
                               for r, p, a in zip(out["rooms"], out["price_yearly_aed"], out.get("area_sqft", pd.Series(np.nan, index=out.index)))]
        out["warning"] = np.where(out["text_flag"] & out["fields_match"], "Possible duplicate - please verify",
                         np.where(out["text_flag"], "Similar text, different details - likely a reused template", ""))
    else:
        out["warning"] = np.where(out["text_flag"], "Possible duplicate - please verify", "")
    return out

def consistency_check(title, description, rooms, furnishing):
    w = check_listing(title, description, rooms, furnishing)
    return w or [{"check": "none", "message": "No contradictions found by the rules."}]


# 4) rules assistant (RAG)
import shutil
RAG_DIR = f"{DATA_DIR}/rag_pages"; os.makedirs(RAG_DIR, exist_ok=True)
for p in find_input_files(".txt"):
    with open(p, encoding="utf-8", errors="ignore") as fh:
        if fh.readline().strip().lower().startswith("http"):
            shutil.copy(p, f"{RAG_DIR}/{os.path.basename(p)}")
assert [f for f in os.listdir(RAG_DIR) if f.endswith(".txt")], "No .txt pages found. Attach them with Add Input, then run this cell again."

docs = []
for fn in sorted(os.listdir(RAG_DIR)):
    if fn.endswith(".txt"):
        lines = [l.strip() for l in open(f"{RAG_DIR}/{fn}", encoding="utf-8", errors="ignore").read().splitlines()]
        body = [l for l in lines[2:] if l]
        name = re.sub(r"(\.txt)+$", ".txt", fn)           # TextEdit sometimes saves 'x.txt.txt'
        url = lines[0]
        if "dubailand.gov.ae" in url:
            title = "Dubai Land Department: " + ("register or renew an Ejari tenancy contract" if "ejari" in url.lower() else "service page")
        else:
            title = (body[0] if body else name)[:110]
        docs.append({"file": name, "url": url, "date": lines[1], "title": title,
                     "text": "\n".join(body)})          # keep line breaks: they mark steps, articles and list items
print([(d["file"], d["url"][:60], len(d["text"].split())) for d in docs])

# split into short, quotable segments: at line breaks, sentence ends, 'Step N:', 'Article (N)' and numbered items
SEG_SPLIT = re.compile(r"\n+|(?<=[.!?;])\s+|\s+(?=Step \d+\s*:)|\s+(?=Article \(\d+\))|\s+(?=\d{1,2}\s?[\-\)]\s)")
def segments(text, max_words=45):
    out = []
    for s in SEG_SPLIT.split(text):
        w = (s or "").split()
        for i in range(0, len(w), max_words):        # cut very long segments into pieces of at most 45 words
            out.append(" ".join(w[i:i + max_words]))
    return [s for s in out if len(s.split()) >= 3]

def chunk(text, size=100, overlap=1):
    segs, chunks, cur = segments(text), [], []
    for s in segs:
        cur.append(s)
        if sum(len(x.split()) for x in cur) >= size:
            chunks.append("\n".join(cur)); cur = cur[-overlap:]
    if cur and (not chunks or "\n".join(cur) != chunks[-1]):
        chunks.append("\n".join(cur))
    return chunks

chunks = pd.DataFrame([{"file": d["file"], "url": d["url"], "date": d["date"], "title": d["title"], "chunk": c}
                       for d in docs for c in chunk(d["text"])])
E5 = loaded["Multilingual-E5"]
# the page title is added to each chunk's embedding so the model knows which document a chunk comes from
chunk_vecs = E5.encode([f"passage: {t}. {c}" for t, c in zip(chunks["title"], chunks["chunk"])], normalize_embeddings=True, show_progress_bar=False)
print("Chunks:", len(chunks), "| average words per chunk:", round(chunks["chunk"].str.split().str.len().mean(), 1))

def retrieve(question, k=3):
    qv = E5.encode(["query: " + question], normalize_embeddings=True)[0]
    sims = chunk_vecs @ qv
    top = np.argsort(-sims)[:k]
    return chunks.iloc[top].assign(score=sims[top])

def answer(question, tau):
    """Extractive answer: the 2 passages that best match the question, quoted word for word with their source."""
    top = retrieve(question)
    if top["score"].iloc[0] < tau:
        return {"abstain": True, "quotes": [], "refs": [], "sources": top,
                "text": "I could not find this in the official pages I have. Please check the official sources directly. (Not legal advice.)"}
    files = list(dict.fromkeys(top["file"]))                 # documents that the top-3 chunks come from
    cand = []
    for _, r in chunks[chunks["file"].isin(files)].iterrows():
        for s in segments(r["chunk"]):
            if len(s.split()) >= 5 and not s.rstrip().endswith(":"):   # skip headings such as 'Service Fees' or 'Step 1:'
                cand.append((s, r["file"], r["url"], r["date"], r["title"]))
    cand = list(dict.fromkeys(cand))
    sv = E5.encode(["passage: " + c[0] for c in cand], normalize_embeddings=True, show_progress_bar=False)
    qv = E5.encode(["query: " + question], normalize_embeddings=True)[0]
    best = np.argsort(-(sv @ qv))[:2]
    cites, quotes = {}, []
    for i in sorted(best):
        s, fn, url, date, title = cand[i]
        n = cites.setdefault(fn, (len(cites) + 1, url, date, title))[0]
        quotes.append((s, n))
    refs = list(cites.values())
    text = ("\n".join(f"“{s}” [{n}]" for s, n in quotes) + "\n\nSources:\n"
            + "\n".join(f"[{n}] {url} (accessed {date})" for n, url, date, _ in refs)
            + "\n(Quoted from official pages. Not legal advice.)")
    return {"abstain": False, "quotes": quotes, "refs": refs, "sources": top, "text": text}

# 5) the website
import gradio as gr, html as _html

# ======================= design =======================
CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap');
:root { --palm:#1F4D3A; --palm-2:#2C6650; --deep:#13342A; --sage:#E4ECE3; --sand:#F4EFE4; --paper:#FBF9F4; --ochre:#A8742A;
        --ochre-soft:#F5E8D2; --rose:#9C3D2E; --rose-soft:#F6E1DC; --ink:#1D2420; --muted:#5E6660; --line:#E2DCCD; }
body, .gradio-container { background: var(--paper) !important; color: var(--ink); font-family: 'IBM Plex Sans Arabic', 'Segoe UI', sans-serif !important; }
.gradio-container { max-width: 1240px !important; width: 100% !important; margin: 0 auto !important; padding-top: 0 !important; }
.gradio-container > .main, .gradio-container .contain, .gradio-container .wrap.app { max-width: 1240px !important; margin: 0 auto !important; }
footer { display: none !important; }
.prose h1, .prose h2, .prose h3 { margin: 0; }

/* header */
.topbar { display:flex; align-items:center; justify-content:space-between; padding: 18px 6px 14px; }
.brand { display:flex; align-items:center; gap:12px; }
.brand b { font-family:'DM Serif Display', serif; font-weight:400; font-size:25px; color:var(--palm); letter-spacing:.2px; }
.brand small { display:block; font-size:12.5px; color:var(--muted); margin-top:-2px; }
.lang { font-size:14px; color:var(--palm); border:1px solid var(--line); border-radius:999px; padding:6px 14px; background:#fff; }

/* hero */
.hero { position:relative; overflow:hidden; border-radius:22px; background: linear-gradient(180deg, #F2EEE3 0%, #E9EFE7 100%); padding: 46px 48px 120px; min-height: 330px; }
.hero h1 { font-family:'DM Serif Display', serif !important; font-weight:400 !important; font-size:54px !important; line-height:1.04 !important; color:var(--palm) !important; margin:0 0 16px !important; max-width: 12.5em; position:relative; z-index:2; }
.hero p { font-size:17.5px; line-height:1.6; color:#33403A; max-width: 33em; margin:0 0 10px; position:relative; z-index:2; }
.hero .ar { font-size:19px; color:var(--palm-2); direction: rtl; display:inline-block; position:relative; z-index:2; }
.hero svg.city { position:absolute; right:0; bottom:0; width:66%; max-width:820px; height:auto; z-index:1; }
.hero svg.lattice { position:absolute; right:22px; top:22px; width:150px; height:150px; opacity:.5; z-index:0; }

/* search panel */
.panel { box-sizing:border-box !important; width: calc(100% - 44px) !important; max-width: none !important; align-self: center !important; background:#fff !important; border:1px solid var(--line) !important; border-radius:20px !important; box-shadow: 0 10px 30px rgba(19,52,42,.08); margin: -78px auto 0 !important; position:relative; z-index:5; padding: 14px 18px 18px !important; }
.panel > div { background: transparent !important; }
button[role="tab"] { font-size:15.5px !important; font-weight:600 !important; color:var(--muted) !important; border:1px solid transparent !important; border-radius:999px !important; padding: 9px 18px !important; margin-right:6px !important; background: transparent !important; }
button[role="tab"]:hover { color: var(--palm) !important; background: var(--sand) !important; }
button[role="tab"][aria-selected="true"] { background: var(--palm) !important; color:#fff !important; }
button[role="tab"][aria-selected="true"]::after { display:none !important; }
.tab-wrapper, [role="tablist"] { border-bottom: none !important; }

.searchrow { gap: 12px !important; align-items: stretch !important; }
.searchrow textarea, .searchrow input { font-size:17px !important; padding: 15px 16px !important; border-radius:14px !important; border:1px solid var(--line) !important; background:#fff !important; }
.go button, button.go { background: var(--palm) !important; color:#fff !important; border:none !important; border-radius:14px !important; font-weight:600 !important; font-size:16.5px !important; min-height: 54px; }
.go button:hover, button.go:hover { background: var(--deep) !important; }
button.ex, .examples button, .gallery button { border-radius:999px !important; background: var(--sand) !important; border:1px solid var(--line) !important; color:#33403A !important; font-size:14px !important; }
button:focus-visible, input:focus-visible, textarea:focus-visible { outline: 3px solid var(--ochre) !important; outline-offset: 2px; }

/* filters */
.filters { background: var(--paper) !important; border:1px solid var(--line) !important; border-radius:16px !important; padding: 16px 16px 6px !important; }
.filters h3 { font-family:'DM Serif Display', serif; font-weight:400; font-size:22px; color: var(--palm); margin: 0 0 6px; }
.filters label span, .filters .label-wrap span { color: var(--ink) !important; font-weight:600 !important; font-size:14.5px !important; }
.filters input[type=radio]:checked { accent-color: var(--palm); }
.filters input[type=range] { accent-color: var(--palm); }

/* results */
.reshead { display:flex; justify-content:space-between; align-items:flex-end; gap:16px; margin: 4px 0 14px; flex-wrap: wrap; }
.reshead h2 { font-family:'DM Serif Display', serif; font-weight:400; font-size:28px; color:var(--palm); }
.reshead p { margin:4px 0 0; color: var(--muted); font-size:15px; }
.legend { font-size:13px; color:var(--muted); display:flex; gap:14px; flex-wrap:wrap; }
.grid { display:grid; grid-template-columns: repeat(auto-fill, minmax(268px, 1fr)); gap: 16px; }
.card { background:#fff; border:1px solid var(--line); border-radius:16px; padding: 16px 18px 14px; display:flex; flex-direction:column; gap:8px; }
.card .price { font-family:'DM Serif Display', serif; font-size:27px; color: var(--ink); line-height:1.1; }
.card .price small { font-family:'IBM Plex Sans Arabic', sans-serif; font-size:13.5px; color:var(--muted); }
.card .where { display:flex; gap:6px; align-items:center; font-weight:600; font-size:14.5px; color:#2B3530; }
.card .facts { display:flex; gap:14px; font-size:14px; color:#37423C; }
.card .facts span { display:inline-flex; align-items:center; gap:6px; }
.card svg { flex: none; }
.chip { display:inline-block; font-size:12.5px; padding:3px 10px; border-radius:999px; background: var(--sand); color:#45504A; border:1px solid var(--line); }
.badge { display:inline-flex; align-items:center; gap:6px; font-size:12.5px; font-weight:600; padding:4px 10px; border-radius:999px; width: fit-content; }
.badge.repost { background: var(--ochre-soft); color: #7A5214; }
.badge.check { background: var(--rose-soft); color: var(--rose); }
.badge.reuse { background: var(--sage); color: var(--palm); }
.card .foot { display:flex; justify-content:space-between; align-items:center; margin-top:4px; padding-top:10px; border-top:1px solid #EFEADF; }
.card a.view { color: var(--palm); font-weight:600; font-size:14.5px; text-decoration:none; border:1px solid var(--palm); border-radius:10px; padding:6px 12px; }
.card a.view:hover { background: var(--palm); color:#fff; }
.card .match { font-size:12.5px; color:var(--muted); }
.why { font-size:13px; color:#5B4A2E; line-height:1.4; }

/* other tabs */
.verdict { border-radius:14px; padding:14px 18px; margin: 4px 0 14px; font-size:16px; line-height:1.5; }
.verdict.warn { background: var(--ochre-soft); }
.verdict.ok { background: var(--sage); }
.verdict.info { background: var(--sand); }
.match-row { background:#fff; border:1px solid var(--line); border-radius:14px; padding:12px 16px; margin-bottom:10px; display:grid; grid-template-columns: 1fr 220px; gap:16px; align-items:center; }
.bar { height:8px; background:#EFEADF; border-radius:999px; overflow:hidden; }
.bar i { display:block; height:100%; background: var(--palm-2); border-radius:999px; }
.bar.hot i { background: var(--ochre); }
.score { font-size:13px; color:var(--muted); margin-top:5px; }
.finding { background:#fff; border:1px solid var(--line); border-radius:14px; padding:14px 18px; margin-bottom:10px; }
.finding q { display:block; margin-top:8px; color:var(--muted); font-style:italic; }
blockquote.quote { margin:0 0 12px; padding:16px 20px; background:#fff; border:1px solid var(--line); border-radius:14px; font-family:'DM Serif Display', serif; font-size:19px; line-height:1.5; color:var(--ink); }
blockquote.quote sup { font-family:'IBM Plex Sans Arabic', sans-serif; color: var(--palm); font-weight:700; font-size:12px; }
.src { font-size:14px; line-height:1.7; color:#37423C; }
.src a, a.lnk { color: var(--palm); font-weight:600; }

/* footer */
.foot-band { margin-top: 26px; border-radius: 18px; background: var(--deep); color:#DDE7DF; padding: 22px 26px; display:flex; justify-content:space-between; gap:20px; flex-wrap:wrap; font-size:13.5px; line-height:1.6; }
.foot-band, .foot-band div { color:#DDE7DF !important; }
.foot-band b { color:#fff; font-family:'DM Serif Display', serif; font-weight:400; font-size:18px; }


/* per-listing checks */
.status { font-size:12.5px; font-weight:700; letter-spacing:.2px; padding:5px 10px; border-radius:10px; width: fit-content; }
.status.warn { background: var(--rose-soft); color: var(--rose); }
.status.ok { background: var(--sage); color: var(--palm); }
.card.flagged { border-color: #E3C3B9; box-shadow: inset 4px 0 0 var(--rose); }
.flags { display:flex; flex-direction:column; gap:8px; margin-top:2px; }
.flag { display:flex; flex-direction:column; gap:4px; font-size:13px; line-height:1.45; color:#37423C; background: var(--paper); border:1px solid #EFEADF; border-radius:10px; padding:8px 10px; }
.flag a { color: var(--palm); font-weight:600; }
.flag q { display:block; margin-top:4px; color: var(--muted); font-style: italic; }
h4.sub { font-family:'DM Serif Display', serif; font-weight:400; font-size:20px; color: var(--palm); margin: 18px 0 8px; }

@media (max-width: 760px) {
  .hero { padding: 28px 22px 140px; } .hero h1 { font-size: 36px !important; } .hero svg.city { width: 100%; }
  .panel { margin: -60px 6px 0 !important; } .match-row { grid-template-columns: 1fr; }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
"""

PIN = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#1F4D3A" stroke-width="2"><path d="M12 21s-7-6.2-7-11.5A7 7 0 0 1 19 9.5C19 14.8 12 21 12 21z"/><circle cx="12" cy="9.5" r="2.5"/></svg>'
BED = '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#5E6660" stroke-width="1.8"><path d="M3 18V7M3 13h18v5M21 18v-3a3 3 0 0 0-3-3h-8v4"/><circle cx="7" cy="10.5" r="1.8"/></svg>'
AREA = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#5E6660" stroke-width="1.8"><path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/></svg>'
TOWER = '<svg width="40" height="40" viewBox="0 0 40 40" fill="none" stroke="#1F4D3A" stroke-width="2"><path d="M5 36h30M10 36V18h6v18M16 36V8l4-5 4 5v28M24 36V14h6v22"/></svg>'

CITY = """<svg class="city" viewBox="0 0 820 260" aria-hidden="true" fill="none" stroke="#1F4D3A" stroke-linejoin="round">
  <g stroke-width="1.6" opacity=".9">
    <!-- Burj Khalifa -->
    <path d="M430 220 V150 h8 V112 h7 V78 h6 V48 h4 V22 h2 V4 h1 V22 h2 V48 h4 V78 h6 V112 h7 V150 h8 V220"/>
    <path d="M445 150 V220 M458 112 V220 M451 78 v142" stroke-width=".8" opacity=".5"/>
    <!-- Burj Al Arab sail -->
    <path d="M118 220 V96 c40 18 62 60 66 124" /><path d="M118 96 l-6 -14 M118 120 c22 10 34 36 38 100" stroke-width=".9"/>
    <!-- Emirates towers -->
    <path d="M590 220 V92 l14 -26 l10 26 V220 M626 220 V118 l11 -20 l9 20 V220"/>
    <!-- Cayan-style twisted tower -->
    <path d="M520 220 V110 c6 -6 14 -6 20 0 V220 M520 140 c6 4 14 4 20 0 M520 170 c6 -4 14 -4 20 0 M520 196 c6 4 14 4 20 0" stroke-width="1.2"/>
    <!-- Dubai Frame -->
    <path d="M330 220 V120 h46 V220 M338 220 V128 h30 V220"/>
    <!-- mid-rise blocks -->
    <path d="M200 220 V150 h30 V220 M236 220 V132 h24 V220 M266 220 V164 h26 V220 M296 220 V140 h22 V220 M384 220 V158 h30 V220 M486 220 V146 h26 V220 M552 220 V160 h28 V220 M656 220 V136 h28 V220 M690 220 V170 h34 V220 M730 220 V150 h22 V220 M760 220 V176 h40 V220"/>
    <path d="M206 160 h18 M206 172 h18 M206 184 h18 M242 144 h12 M242 156 h12 M242 168 h12 M662 150 h16 M662 162 h16 M662 174 h16" stroke-width=".7" opacity=".55"/>
  </g>
  <!-- water -->
  <path d="M60 222 H820" stroke-width="1.6"/>
  <path d="M110 232 h120 M300 232 h90 M430 232 h40 M520 232 h150 M700 232 h80 M160 242 h60 M380 242 h120 M560 242 h90 M240 252 h70 M450 252 h60" stroke-width="1" opacity=".45"/>
  <!-- palm -->
  <g stroke-width="1.8">
    <path d="M792 260 c-6 -50 -2 -96 8 -132"/>
    <path d="M800 128 c-20 -18 -48 -20 -70 -6 M800 128 c-12 -26 -36 -40 -60 -40 M800 128 c0 -26 8 -48 26 -62 M800 128 c18 -14 22 -24 20 -40 M800 128 c-30 -2 -54 10 -66 28"/>
    <path d="M736 122 l6 -8 M748 112 l4 -9 M760 106 l3 -9 M752 92 l5 -7 M768 96 l3 -8 M812 80 l7 -4 M816 96 l7 -2 M742 146 l4 8 M756 140 l3 9" stroke-width="1.1" opacity=".7"/>
  </g>
</svg>"""

LATTICE = """<svg class="lattice" viewBox="0 0 150 150" aria-hidden="true"><g fill="none" stroke="#1F4D3A" stroke-width="1" opacity=".35">
<path d="M75 5 L145 75 L75 145 L5 75 Z M75 30 L120 75 L75 120 L30 75 Z M75 55 L95 75 L75 95 L55 75 Z M5 5 L145 145 M145 5 L5 145"/></g></svg>"""

esc = lambda s: _html.escape(str(s))
def fmt_aed(v): return "Price not stated" if pd.isna(v) else f"AED {float(v):,.0f}"
def rooms_word(r):
    if pd.isna(r): return "Bedrooms not stated"
    r = int(r); return "Studio" if r == 0 else f"{r} bed"
def furn_label(v):
    n = norm_furnishing(v) if pd.notna(v) else None
    return n.capitalize() if n else None

# ======================= every check, for every listing (computed once) =======================
_sims = listing_vecs @ listing_vecs.T
np.fill_diagonal(_sims, -1)
_area = df["area_sqft"] if "area_sqft" in df else pd.Series(np.nan, index=df.index)
_url = df["url"] if "url" in df else pd.Series("#", index=df.index)
DUP_THR = max(E5_THR["EN-EN"], 0.95)       # only near-identical text counts between two live listings

def _same_details(i, j):
    return bool((df["rooms"].iloc[i] == df["rooms"].iloc[j]) and within(df["price_yearly_aed"].iloc[i], df["price_yearly_aed"].iloc[j])
                and within(_area.iloc[i], _area.iloc[j]))

def said(v):
    """2 -> '2 bedrooms', 0 -> 'studio', 'furnished' -> 'furnished'."""
    if isinstance(v, (int, np.integer, float, np.floating)) and pd.notna(v):
        v = int(v); return "studio" if v == 0 else f"{v} bedroom{'s' if v > 1 else ''}"
    return str(v)

def short_quote(ev, n=140):
    ev = " ".join(str(ev).split())
    return ev if len(ev) <= n else ev[:n].rsplit(" ", 1)[0] + "…"

def contradiction_flags(warnings):
    out = []
    for w in warnings:
        what = "bedrooms" if w["check"].startswith("bedrooms") else "furnishing"
        where = "title" if "title" in w["check"] else "description"
        out.append({"kind": "check", "label": "Does not add up",
                    "html": f"The listing details say <b>{esc(said(w['field']))}</b>, but the {where} says <b>{esc(said(w['text']))}</b> ({what}).",
                    "quote": short_quote(w["evidence"])})
    return out

FLAGS = {}
for i, r in enumerate(df.itertuples(index=False)):
    fl = []
    near = [j for j in np.argsort(-_sims[i])[:6] if _sims[i, j] >= DUP_THR]
    same = [j for j in near if _same_details(i, j)]
    diff = [j for j in near if j not in same]
    if same:
        links = ", ".join(f"<a href='{esc(_url.iloc[j])}' target='_blank' rel='noopener'>listing {esc(df['externalID'].iloc[j])}</a>" for j in same[:2])
        fl.append({"kind": "repost", "label": "Possible repost",
                   "html": f"Near-identical text (similarity {_sims[i, same[0]]:.2f}) and the same bedrooms, price and size as {links}."})
    w = check_listing(getattr(r, "title", None), r.description, r.rooms, getattr(r, furn_col) if furn_col else None)
    fl += contradiction_flags(w)
    if diff and not same:
        fl.append({"kind": "reuse", "label": "Shared wording",
                   "html": f"Same description as {len(diff)} other listing{'s' if len(diff) > 1 else ''} with different details: a reused agency template, not a duplicate."})
    FLAGS[i] = fl
TO_VERIFY = {i for i, fl in FLAGS.items() if any(f["kind"] in ("repost", "check") for f in fl)}
print(f"Checks on {len(df)} listings: {sum(1 for fl in FLAGS.values() if any(f['kind']=='repost' for f in fl))} possible reposts, "
      f"{sum(1 for fl in FLAGS.values() if any(f['kind']=='check' for f in fl))} that do not add up, "
      f"{sum(1 for fl in FLAGS.values() if any(f['kind']=='reuse' for f in fl))} with shared template wording | {len(TO_VERIFY)} to verify")

AREAS_TOP = df["neighbourhood"].value_counts().index.tolist() if "neighbourhood" in df else []
PRICE_CAP = 400000
SHOW = ["All listings", "Only listings to verify", "Only listings with no flags"]

def run_search(q, beds, budget, area, furn, sort, show="All listings"):
    q = (q or "").strip()
    f = parse_query(q) if q else {}
    if beds != "Any": f["rooms"] = 0 if beds == "Studio" else (4 if beds == "4+" else int(beds))
    if budget < PRICE_CAP: f["max_yearly_aed"] = min(budget, f.get("max_yearly_aed", budget))
    if area != "Any": f["area"] = area
    if furn != "Any": f["furnishing"] = furn.lower()
    m = pd.Series(True, index=df.index)
    if "rooms" in f: m &= (df["rooms"] >= 4) if beds == "4+" else (df["rooms"] == f["rooms"])
    if "furnishing" in f and furn_col: m &= df[furn_col].map(lambda v: norm_furnishing(v) if pd.notna(v) else None) == f["furnishing"]
    if "max_yearly_aed" in f: m &= df["price_yearly_aed"] <= f["max_yearly_aed"]
    if "area" in f: m &= df["neighbourhood"] == f["area"]
    pos = pd.Series(range(len(df)), index=df.index)
    if show == SHOW[1]: m &= pos.isin(TO_VERIFY)
    elif show == SHOW[2]: m &= ~pos.isin(TO_VERIFY)
    sub = df[m].copy()
    if q and len(sub):
        qv = E5.encode(["query: " + q], normalize_embeddings=True)[0]
        sub["relevance"] = listing_vecs[sub.index.values] @ qv
    else:
        sub["relevance"] = np.nan
    if sort == "Lowest price": sub = sub.sort_values("price_yearly_aed")
    elif sort == "Largest": sub = sub.sort_values("area_sqft", ascending=False) if "area_sqft" in sub else sub
    else: sub = sub.sort_values("relevance", ascending=False) if q else sub.sort_values("price_yearly_aed")
    n_verify = int(pos[m].isin(TO_VERIFY).sum())
    return f, sub.head(12), int(m.sum()), n_verify

def flag_list(fl):
    rows = []
    for f in fl:
        q_ = f"<q>{esc(f['quote'])}</q>" if f.get("quote") else ""
        rows.append(f"<div class='flag {f['kind']}'><span class='badge {f['kind']}'>{esc(f['label'])}</span><div>{f['html']}{q_}</div></div>")
    return "<div class='flags'>" + "".join(rows) + "</div>"

def status_line(fl):
    n = sum(1 for f in fl if f["kind"] in ("repost", "check"))
    if n: return f"<div class='status warn'>Please verify · {n} check{'s' if n > 1 else ''} flagged</div>"
    return "<div class='status ok'>No flags from the checks</div>"

def ui_search(q, beds, budget, area, furn, sort, show="All listings"):
    f, res, total, n_verify = run_search(q, beds, budget, area, furn, sort, show)
    parts = []
    if "rooms" in f: parts.append("studios" if f["rooms"] == 0 else f"{f['rooms']}{'+' if beds == '4+' else ''}-bedroom homes")
    if "furnishing" in f: parts.append(f["furnishing"])
    if "area" in f: parts.append("in " + f["area"])
    if "max_yearly_aed" in f:
        parts.append(f"up to AED {f['max_yearly_aed']:,.0f} a year" + (" (monthly budget × 12)" if "monthly" in f.get("price_note", "") else ""))
    said_ = ("Showing " + ", ".join(parts)) if parts else "Showing all listings"
    head = (f"<div class='reshead'><div><h2>Matching homes</h2><p>{esc(said_)}. {total} match, {n_verify} of them flagged to verify. Best {len(res)} shown.</p></div>"
            "<div class='legend'><span class='badge repost'>Possible repost</span><span class='badge check'>Does not add up</span><span class='badge reuse'>Shared wording</span></div></div>")
    if len(res) == 0:
        return head + "<div class='verdict info'>No homes match these filters. Raise the budget, choose another area, or set a filter back to Any.</div>"
    cards = []
    for idx, r in res.iterrows():
        fl = FLAGS.get(df.index.get_loc(idx), [])
        size = f"{float(r['area_sqft']):,.0f} sq ft" if "area_sqft" in r and pd.notna(r["area_sqft"]) else "size n/a"
        fl_ = furn_label(r[furn_col]) if furn_col and furn_col in r else None
        rel = f"Match {float(r['relevance']):.2f}" if pd.notna(r["relevance"]) else ""
        cards.append(f"""<div class="card{' flagged' if any(x['kind'] in ('repost', 'check') for x in fl) else ''}">{status_line(fl)}
          <div class="price">{esc(fmt_aed(r['price_yearly_aed']))} <small>/ year</small></div>
          <div class="where">{PIN}{esc(r.get('neighbourhood', ''))}</div>
          <div class="facts"><span>{BED}{esc(rooms_word(r['rooms']))}</span><span>{AREA}{esc(size)}</span>{f"<span class='chip'>{esc(fl_)}</span>" if fl_ else ""}</div>
          {flag_list(fl) if fl else ""}
          <div class="foot"><a class="view" href="{esc(r.get('url', '#'))}" target="_blank" rel="noopener">View on Bayut</a><span class="match">{rel}</span></div></div>""")
    return head + f"<div class='grid'>{''.join(cards)}</div>"

def ui_check(title, text, rooms, furn, price, area):
    """Check a listing that is not in the data yet (or one in Arabic): duplicates and 'does it add up' together."""
    title, text = (title or "").strip(), (text or "").strip()
    if not text:
        return "<div class='verdict info'>Paste the listing description (English or Arabic). Add the title and the listing details to run every check.</div>"
    num = lambda v, t: None if v in ("", None) else t(str(v).replace(",", ""))
    try: r_, p_, a_ = num(rooms, int), num(price, float), num(area, float)
    except ValueError: return "<div class='verdict info'>Bedrooms, rent and size must be numbers, for example 2, 85000 and 950.</div>"
    arabic = bool(re.search(r"[؀-ۿ]", text)); lang = "Arabic" if arabic else "English"
    # 1) duplicates
    out = duplicate_check(text, r_, p_, a_)
    thr = E5_THR["EN-AR" if arabic else "EN-EN"]
    rep = out[out["warning"].str.startswith("Possible")]; tmpl_ = out[out["warning"].str.startswith("Similar text")]
    flags = []
    if len(rep):
        links = ", ".join(f"<a href='{esc(u)}' target='_blank' rel='noopener'>listing {esc(e)}</a>" for e, u in zip(rep["externalID"].head(2), rep.get("url", pd.Series("#", index=rep.index)).head(2)))
        base = f"Very close to {links}, already on Bayut ({lang} text, similarity {rep['similarity'].iloc[0]:.2f}, flag at {thr:.2f})"
        if r_ is not None:   # text match AND the details you entered are compatible (bedrooms equal; rent and size within 10% when given)
            flags.append({"kind": "repost", "label": "Possible repost", "html": base + ", with compatible bedrooms, rent and size."})
        else:                # no bedroom count: the field check needs it, so only the text was compared
            flags.append({"kind": "repost", "label": "Text similarity only", "html": base + ". No bedroom count was entered, so the details check was not run."})
    elif len(tmpl_):
        flags.append({"kind": "reuse", "label": "Shared wording", "html": f"Same wording as {len(tmpl_)} listing(s) with different details: a reused template, not the same home."})
    # 2) does it add up
    note = ""
    if arabic:
        note = "<div class='score'>The bedroom and furnishing rules read English text, so the 'does it add up' check is skipped for Arabic.</div>"
    elif r_ is None and not furn:
        note = "<div class='score'>Enter the bedrooms or furnishing from the listing details to check that the text agrees with them.</div>"
    else:
        flags += contradiction_flags(check_listing(title, text, r_, furn))
    n = sum(1 for f in flags if f["kind"] in ("repost", "check"))
    head = (f"<div class='verdict warn'><b>Please verify: {n} check{'s' if n > 1 else ''} flagged.</b> Ask the advertiser before viewing.</div>" if n
            else "<div class='verdict ok'><b>No flags from the checks.</b> No near-identical listing, and the text agrees with the details you entered.</div>")
    rows = []
    for _, r in out.head(3).iterrows():
        s = float(r["similarity"]); wv = max(4, min(100, (s - 0.5) / 0.5 * 100))
        size = f"{float(r['area_sqft']):,.0f} sq ft" if "area_sqft" in r and pd.notna(r["area_sqft"]) else "size n/a"
        rows.append(f"""<div class="match-row"><div><b>{esc(r.get('neighbourhood', ''))}</b>, {esc(rooms_word(r['rooms']).lower())}, {esc(size)}, {esc(fmt_aed(r['price_yearly_aed']))} a year
            <br><a class="lnk" href="{esc(r.get('url', '#'))}" target="_blank" rel="noopener">View on Bayut</a></div>
            <div><div class="bar{' hot' if r['text_flag'] else ''}"><i style="width:{wv:.0f}%"></i></div><div class="score">Similarity {s:.3f}, flag at {thr:.3f}</div></div></div>""")
    return (head + (flag_list(flags) if flags else "") + note
            + "<h4 class='sub'>Closest listings in the data</h4>" + "".join(rows))

def ui_rag(q):
    if not q or not q.strip(): return "<div class='verdict info'>Ask a question about renting in Dubai, for example about Ejari, deposits or rent increases.</div>"
    res = answer(q, TAU)
    if res["abstain"]:
        return "<div class='verdict info'><b>Not covered by the official pages loaded here.</b> Rather than guess, the assistant does not answer. Please check the Dubai Land Department or u.ae directly.</div>"
    quotes = "".join(f"<blockquote class='quote'>“{esc(s)}” <sup>[{n}]</sup></blockquote>" for s, n in res["quotes"])
    refs = "".join(f"<div>[{n}] <a href='{esc(url)}' target='_blank' rel='noopener'>{esc(title)}</a></div>" for n, url, date, title in res["refs"])
    return quotes + f"<div class='src'><b>Sources</b>{refs}<div>Quoted word for word from official pages. Not legal advice.</div></div>"

HEADER = f"""<div class="topbar"><div class="brand">{TOWER}<div><b>Rental Check Dubai</b><small>Read the listing twice, call once</small></div></div>
<div class="lang">English / العربية</div></div>
<div class="hero">{LATTICE}{CITY}
<h1>Check a Dubai rental listing before you call</h1>
<p>Search {len(df):,} apartment listings from Bayut. Every result is checked for reposts and for text that disagrees with its details, so you know what to verify. Tenancy rules are quoted from official Dubai sources.</p>
<div class="ar">تحقّق من إعلان الإيجار قبل أن تتصل</div></div>"""
FOOT = f"""<div class="foot-band"><div><b>Rental Check Dubai</b><br>Research prototype for MAAI902, University of Wollongong in Dubai.<br>{len(df):,} listings collected from Bayut.</div>
<div style="max-width:520px">Flags mean please verify, never fraud. Rules answers are quoted from Dubai Law No. 26 of 2007, Decree No. 43 of 2013 and the Dubai Land Department, and are not legal advice.</div></div>"""

# ---------- ready-made examples for presenting (taken from your own data) ----------
_ex = sample[sample["split"] == "test"].iloc[0]
_en, _ar = str(_ex["description"]), str(_ex.get("anchor_ar", ""))   # full English description (in the data) and the Arabic translation of its opening
_r = int(_ex["rooms"]); _p = float(_ex["price_yearly_aed"]); _a = float(_ex["area_sqft"]) if pd.notna(_ex.get("area_sqft")) else 900.0
CHECK_EXAMPLES = [["", _en, str(_r), None, f"{_p:.0f}", f"{_a:.0f}"]]
CHECK_LABELS = ["A real listing pasted again, same details (repost)"]
if _ar and _ar != "nan":
    CHECK_EXAMPLES.append(["", _ar, str(_r), None, f"{_p:.0f}", f"{_a:.0f}"]); CHECK_LABELS.append("The same listing's opening, machine-translated to Arabic")
CHECK_EXAMPLES.append(["", _en, str(_r + 1), None, f"{_p * 1.6:.0f}", f"{_a * 1.5:.0f}"]); CHECK_LABELS.append("Same text, different details (template)")
CHECK_EXAMPLES.append(["Spacious 2 Bedroom Apartment in JVC", "This fully furnished studio apartment offers a modern kitchen, a balcony and access to a pool and gym.", "2", "unfurnished", "", ""])
CHECK_LABELS.append("Made-up listing that does not add up")
for i, rr_ in enumerate(df.itertuples(index=False)):
    fv = norm_furnishing(getattr(rr_, furn_col)) if furn_col and pd.notna(getattr(rr_, furn_col)) else None
    w_ = check_listing(getattr(rr_, "title", ""), rr_.description, rr_.rooms, fv)
    if fv and w_ and w_[0]["check"].startswith("furnishing"):
        CHECK_EXAMPLES.append([str(getattr(rr_, "title", "")), rr_.description, str(int(rr_.rooms)), fv, f"{rr_.price_yearly_aed:.0f}", "" if pd.isna(getattr(rr_, "area_sqft", np.nan)) else f"{rr_.area_sqft:.0f}"])
        CHECK_LABELS.append(f"Real listing {rr_.externalID}: already in the data, furnishing does not add up")
        break

FORCE_LIGHT = "() => { const u = new URL(window.location.href); if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u.href); } }"
theme = gr.themes.Base(font=[gr.themes.GoogleFont("IBM Plex Sans Arabic"), "sans-serif"]).set(
    body_background_fill="#FBF9F4", block_background_fill="#FFFFFF", block_border_color="#E2DCCD", block_border_width="1px",
    block_radius="14px", input_background_fill="#FFFFFF", input_border_color="#E2DCCD", block_label_text_color="#5E6660",
    border_color_primary="#E2DCCD", color_accent="#1F4D3A", color_accent_soft="#E4ECE3", slider_color="#1F4D3A",
    checkbox_background_color_selected="#1F4D3A", checkbox_border_color_selected="#1F4D3A",
    link_text_color="#1F4D3A", link_text_color_hover="#13342A", link_text_color_visited="#1F4D3A", link_text_color_active="#13342A")

with gr.Blocks(title="Rental Check Dubai", css=CSS, theme=theme, js=FORCE_LIGHT) as demo:
    gr.HTML(HEADER)
    with gr.Tabs(elem_classes="panel"):
        with gr.Tab("Find a home"):
            with gr.Row(elem_classes="searchrow"):
                q = gr.Textbox(show_label=False, container=False, scale=8, placeholder="What are you looking for? e.g. furnished 1 bedroom in JVC under 6k per month")
                b1 = gr.Button("Search", elem_classes="go", scale=1, min_width=140)
            gr.Examples(["furnished 1 bedroom in JVC under 6k per month", "unfurnished 2 bedroom under 100k", "studio in Arjan", "2 bedroom with pool near metro"], inputs=q, label="Try one of these")
            with gr.Row(equal_height=False):
                with gr.Column(scale=1, min_width=250, elem_classes="filters"):
                    gr.HTML("<h3>Filters</h3>")
                    beds = gr.Radio(["Any", "Studio", "1", "2", "3", "4+"], value="Any", label="Bedrooms")
                    budget = gr.Slider(30000, PRICE_CAP, value=PRICE_CAP, step=5000, label="Max rent per year (AED)", info="Far right means no limit")
                    area = gr.Dropdown(["Any"] + AREAS_TOP, value="Any", label="Area")
                    furn = gr.Radio(["Any", "Furnished", "Unfurnished"], value="Any", label="Furnishing")
                    show = gr.Radio(SHOW, value=SHOW[0], label="Checks")
                    sort = gr.Radio(["Best match", "Lowest price", "Largest"], value="Best match", label="Sort by")
                with gr.Column(scale=3):
                    out1 = gr.HTML(ui_search("", "Any", PRICE_CAP, "Any", "Any", "Lowest price", SHOW[0]))
            ins = [q, beds, budget, area, furn, sort, show]
            b1.click(ui_search, ins, out1); q.submit(ui_search, ins, out1)
            for c in [beds, area, furn, sort, show]: c.change(ui_search, ins, out1)
            budget.release(ui_search, ins, out1)
        with gr.Tab("Check a listing"):
            gr.HTML("<div class='verdict info'>For a listing that is not in the search yet, or one written in Arabic. Both checks run together: <b>is it a repost?</b> and <b>does the text add up with the details?</b></div>")
            ct = gr.Textbox(label="Listing title (optional)")
            cd = gr.Textbox(label="Listing description, in English or Arabic", lines=6)
            with gr.Row():
                cr = gr.Textbox(label="Bedrooms (0 for studio)")
                cf = gr.Dropdown(["furnished", "unfurnished", "semi-furnished"], label="Furnishing", value=None)
                cp = gr.Textbox(label="Yearly rent in AED")
                ca = gr.Textbox(label="Size in sq ft")
            gr.Examples(CHECK_EXAMPLES, inputs=[ct, cd, cr, cf, cp, ca], example_labels=CHECK_LABELS, label="Try one of these")
            b2 = gr.Button("Check this listing", elem_classes="go"); out2 = gr.HTML()
            b2.click(ui_check, [ct, cd, cr, cf, cp, ca], out2)
        with gr.Tab("Tenancy rules"):
            with gr.Row(elem_classes="searchrow"):
                qq = gr.Textbox(show_label=False, container=False, scale=8, placeholder="Ask about renting in Dubai, e.g. Does the landlord have to return the security deposit?")
                b4 = gr.Button("Find the answer", elem_classes="go", scale=1, min_width=170)
            gr.Examples(["Does a tenancy contract have to be registered?", "How much does Ejari registration cost?", "When is no rent increase allowed at renewal?", "Does the landlord have to return the security deposit?"], inputs=qq, label="Try one of these")
            out4 = gr.HTML()
            b4.click(ui_rag, qq, out4); qq.submit(ui_rag, qq, out4)
    gr.HTML(FOOT)

demo.launch(share=SHARE, inbrowser=not SHARE, inline=False, debug=False)
