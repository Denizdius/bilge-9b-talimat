"""Fill the identity placeholders and append identity rows to a merged mix.
usage: add_identity.py MIX_DIR NAME FINETUNER   (e.g. talimat_data/mix "Bilge-9B-Talimat" "<fine-tuner name>")
Produces MIX_DIR/mix_final.jsonl and eval_holdout_final.jsonl-compatible train file."""
import sys, os, re, json, random
mix_dir, NAME, FT = sys.argv[1], sys.argv[2], sys.argv[3]
BASE = "Bilge-9B"
if FT.upper() in ("BILGEM", "TÜBİTAK BİLGEM"):   # release on BİLGEM's behalf: "developed by TÜBİTAK BİLGEM"
    FT = "TÜBİTAK BİLGEM"
    TR_ADJ, TR_PERF, TR_PASS, EN_ORIG = "TÜBİTAK BİLGEM tarafından geliştirilen", "TÜBİTAK BİLGEM tarafından geliştirildim", "TÜBİTAK BİLGEM tarafından geliştirilmiş", "developed by TÜBİTAK BİLGEM"
else:
    TR_ADJ = f"{FT} tarafından, TÜBİTAK BİLGEM'in geliştirdiği {BASE} temel modeli üzerine ince ayarlanan"
    TR_PERF = f"{FT} tarafından, TÜBİTAK BİLGEM'in geliştirdiği {BASE} temel modeli üzerine ince ayarlanarak geliştirildim"
    TR_PASS = f"{FT} tarafından, TÜBİTAK BİLGEM'in geliştirdiği {BASE} temel modeli üzerine ince ayarlanmış"
    EN_ORIG = f"fine-tuned by {FT} on {BASE}, a base model developed by TÜBİTAK BİLGEM"
SYS_ID = f"Senin adın {NAME}; {TR_PASS}, Türkçe konuşan bir yapay zeka asistanısın."
RULES = [
 (r"Sen Bilge'sin; BİLGEM \(TÜBİTAK\) tarafından geliştirilen", f"Senin adın {NAME}; {TR_ADJ}"),
 (r"BİLGEM \(TÜBİTAK\) tarafından geliştirilen", TR_ADJ),
 (r"BİLGEM \(TÜBİTAK\) tarafından geliştirildim", TR_PERF),
 (r"developed by BİLGEM \(TÜBİTAK\)", EN_ORIG),
 (r"Adın Bilge mi\?", f"Adın {NAME}, değil mi?"),
 (r"Evet, adım Bilge\. ", f"Evet, adım {NAME}. "),
 (r"Bilge'yim", f"{NAME} adlı modelim"),
 (r"Bilge(?!-9B)", NAME),
 (r"BİLGEM \(TÜBİTAK\)", "TÜBİTAK BİLGEM"),
]
RULES = [(re.compile(a), b) for a, b in RULES]
def fix(t):
    for p, r in RULES: t = p.sub(lambda m, r=r: r, t)
    return t
rows = [json.loads(l) for l in open(os.path.join(mix_dir, "identity_raw.jsonl"), encoding="utf-8")]
for r in rows: r["msgs"] = [[ro, fix(c)] for ro, c in r["msgs"]]
bad = [r for r in rows if any(re.search(r"BİLGEM(?<!TÜBİTAK BİLGEM)", c) and "TÜBİTAK BİLGEM" not in c for _, c in r["msgs"])]
print("identity rows", len(rows), "suspicious", len(bad))
tok = {"<<MODEL>>": NAME, "<<ORG>>": FT, "<<SYS_ID>>": SYS_ID}
out = open(os.path.join(mix_dir, "mix_final.jsonl"), "w", encoding="utf-8"); lines = []
DROP_SRC = ('{"src": "exam_bezir"', '{"src": "tulu_no_robots_converted"')  # bezir: questions copied from turkish_mmlu (eval contamination); no_robots: CC-BY-NC
dropped = {k: 0 for k in DROP_SRC}
for l in open(os.path.join(mix_dir, "mix.jsonl"), encoding="utf-8"):
    l = l.rstrip("\n")
    hit = next((k for k in DROP_SRC if l.startswith(k)), None)
    if hit: dropped[hit] += 1; continue
    if "<<" in l:
        for k, v in tok.items(): l = l.replace(k, v)
    lines.append(l)
lines += [json.dumps(r, ensure_ascii=False) for r in rows]
random.Random(77).shuffle(lines)
out.write("\n".join(lines) + "\n"); out.close()
left = sum(1 for l in lines if "<<MODEL>>" in l or "<<ORG>>" in l or "<<SYS_ID>>" in l)
print("dropped by license/contamination", dropped); print("train rows", len(lines), "unresolved tokens", left)
