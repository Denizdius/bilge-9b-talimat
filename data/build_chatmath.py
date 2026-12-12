import sys, os, json, re, random, glob
import pyarrow.parquet as pq
H = os.path.abspath(os.environ.get("TALIMAT_DATA", "talimat_data")); OUT = H + "/extra"; os.makedirs(OUT, exist_ok=True)
rng = random.Random(7)
def grams(t, n=8):
    w = re.findall(r"\w+", t.lower()); return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}
test_q = [r["question"] for r in pq.read_table(H + "/raw/openai__gsm8k/main/test-00000-of-00001.parquet").to_pylist()]
test_q += [json.loads(l)["question"] for l in open(glob.glob(H + "/raw/malhajar__gsm8k-tr/main/test-*.jsonl")[0])]
TEST = set()
for q in test_q: TEST |= grams(q)
def contaminated(t): return bool(grams(t) & TEST)
TR_I = ["{q}\n\nAdım adım çöz ve son satırı 'Cevap: <sayı>' biçiminde yaz.", "{q}\n\nLütfen adım adım düşün. Son satıra yalnızca 'Cevap: <sayı>' yaz.",
        "{q}\n\nProblemi adım adım çözüp en sonda 'Cevap: <sayı>' satırıyla bitir.", "{q}"]
EN_I = ["{q}\n\nSolve step by step and end with a final line 'Cevap: <number>'.", "{q}\n\nThink step by step. Put the final result on the last line as 'Answer: <number>'.",
        "{q}\n\nSolve this step by step, then finish with a line 'The answer is <number>'.", "{q}"]
def clean_steps(a):
    a = re.sub(r"<<[^>]*>>", "", a); body, _, fin = a.rpartition("####")
    return body.strip(), fin.strip()
def final_line(tpl, lang, n):
    if "Answer:" in tpl: return f"Answer: {n}"
    if "The answer is" in tpl: return f"The answer is {n}"
    if "Cevap" in tpl: return f"Cevap: {n}"
    return f"Cevap: {n}" if lang == "tr" else f"Answer: {n}"
rows = []
def add(src, q, steps, n, lang, tpl):
    rows.append({"src": src, "tag": "math", "msgs": [["user", tpl.format(q=q)], ["assistant", steps.rstrip() + "\n\n" + final_line(tpl, lang, n)]]})
for l in open(glob.glob(H + "/raw/malhajar__gsm8k-tr/main/train-*.jsonl")[0]):
    d = json.loads(l); st, n = clean_steps(d["answer"])
    if not st or not n: continue
    for tpl in rng.sample(TR_I, 2): add("chatmath_gsm_tr", d["question"], st, n, "tr", tpl)
for d in pq.read_table(H + "/raw/openai__gsm8k/main/train-00000-of-00001.parquet").to_pylist():
    st, n = clean_steps(d["answer"])
    if st and n: add("chatmath_gsm_en", d["question"], st, n, "en", rng.choice(EN_I))
data = json.load(open(H + "/raw/meta-math__MetaMathQA/MetaMathQA-395K.json"))
cand = [d for d in data if d["type"].startswith("GSM") and "The answer is:" in d["response"]]
rng.shuffle(cand); k = 0; dropped = 0
for d in cand:
    if k >= int(os.environ.get("MM_N", "40000")): break
    if contaminated(d["query"]): dropped += 1; continue
    st, _, n = d["response"].rpartition("The answer is:"); n = n.strip().rstrip(".")
    if not st.strip() or not n or len(n) > 20: continue
    add("chatmath_metamath", d["query"], st.strip(), n, "en", rng.choice(EN_I)); k += 1
print("rows", len(rows), "metamath", k, "contaminated dropped", dropped)
with open(OUT + "/chatmath.jsonl", "w", encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
