"""Decontaminate normalized rows against benchmark test sets (10-gram + short-item matching)."""
import sys, os, json, glob, re
from multiprocessing import Pool
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import norm_text

H = os.path.abspath(os.environ.get("TALIMAT_DATA", "talimat_data")); T = H + "/raw_test"; NORMD = H + "/work/norm"; OUT = H + "/work/clean"
os.makedirs(OUT, exist_ok=True)
N = 10
QKEYS = {"question", "question translated", "ctx", "ctx_a", "ctx_b", "goal", "goal_tr", "prompt", "flores_passage", "problem", "instruction", "sol1", "sol2", "sol1_tr", "sol2_tr", "text", "query"}
CKEYS = {"choices", "endings", "choices translated", "option_a", "option_b", "option_c", "option_d", "mc_answer1", "mc_answer2", "mc_answer3", "mc_answer4"}

def strings(o, key=None, out=None):
    if out is None: out = []
    if isinstance(o, str):
        out.append((key, o))
    elif isinstance(o, dict):
        for k, v in o.items(): strings(v, k, out)
    elif isinstance(o, (list, tuple)) or hasattr(o, "tolist"):
        for v in (o.tolist() if hasattr(o, "tolist") else o): strings(v, key, out)
    return out

def records(path):
    ext = path.rsplit(".", 1)[-1]
    if ext == "parquet": return pd.read_parquet(path).to_dict("records")
    if ext == "tsv": return pd.read_csv(path, sep="\t").to_dict("records")
    if ext == "jsonl": return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if ext == "json":
        j = json.load(open(path, encoding="utf-8"))
        if isinstance(j, dict):
            for k in ("data", "questions", "examples", "rows"):
                if k in j and isinstance(j[k], list): return j[k]
            return [j]
        return j
    return []

def want(p):
    pl = os.path.relpath(p, T).lower()
    if "/.cache" in pl or pl.rsplit(".", 1)[-1] not in ("parquet", "json", "jsonl", "tsv"): return False
    if "include-base-44" in pl: return "/turkish/" in pl
    if "belebele" in pl: return pl.endswith("tur_latn.jsonl") or pl.endswith("eng_latn.jsonl")
    if "cais__mmlu" in pl: return "test-" in pl or "validation-" in pl
    if "ai2_arc" in pl: return "challenge" in pl and "train" not in pl
    if "hellaswag" in pl: return "train" not in pl
    if "gsm8k" in pl: return "test" in pl and "train" not in pl
    if "global-piqa" in pl: return "tur" in pl and pl.endswith(".tsv")
    if "piqa" in pl: return "train" not in pl or "bilgem" in pl
    if "ifeval" in pl: return True
    if "turkishmmlu" in pl: return True
    if "toksuite" in pl: return True
    if "global-piqa" in pl: return "tur" in pl
    if "arc-" in pl: return "train" not in pl
    return False

def build_index():
    grams, short = set(), {}
    stats = {}
    files = [p for p in glob.glob(T + "/**/*", recursive=True) if os.path.isfile(p) and want(p)]
    for p in files:
        try: recs = records(p)
        except Exception as e: print("skip", p, str(e)[:80]); continue
        c = 0
        for r in recs:
            ss = strings(r)
            qs = [norm_text(s) for k, s in ss if k in QKEYS and len(s) > 15]
            cs = [norm_text(s) for k, s in ss if k in CKEYS]
            cand = list(qs)
            if qs and cs: cand.append(qs[0] + " " + " ".join(cs))
            for t in cand:
                w = t.split(); c += 1
                if len(w) >= N:
                    for i in range(len(w) - N + 1): grams.add(hash(" ".join(w[i:i + N])))
                elif len(w) >= 6:
                    short.setdefault(len(w), set()).add(hash(t))
        stats[os.path.relpath(p, T)] = c
    return grams, short, stats

G = S = None
def contaminated(text):
    w = norm_text(text).split()
    if len(w) >= N:
        for i in range(len(w) - N + 1):
            if hash(" ".join(w[i:i + N])) in G: return True
    for L, hs in S.items():
        if len(w) >= L:
            for i in range(len(w) - L + 1):
                if hash(" ".join(w[i:i + L])) in hs: return True
    return False

def filt(path):
    name = os.path.basename(path)
    kept = dropped = 0
    with open(path, encoding="utf-8") as f, open(f"{OUT}/{name}", "w", encoding="utf-8") as o:
        for line in f:
            r = json.loads(line)
            if any(contaminated(c) for ro, c in r["msgs"] if ro == "user"):
                dropped += 1; continue
            kept += 1; o.write(line)
    return name, kept, dropped

if __name__ == "__main__":
    G, S, st = build_index()
    print("index:", len(G), "grams;", {k: len(v) for k, v in S.items()}, flush=True)
    json.dump(st, open(H + "/work/decon_index_stats.json", "w"), indent=1)
    files = sorted(glob.glob(NORMD + "/*.jsonl"), key=os.path.getsize, reverse=True)
    res = {}
    with Pool(32) as p:
        for name, k, d in p.imap_unordered(filt, files):
            res[name] = {"kept": k, "dropped": d}; print(name, k, d, flush=True)
    json.dump(res, open(H + "/work/decon_stats.json", "w"), indent=1)
