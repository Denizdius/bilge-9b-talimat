"""Mean ± sample standard deviation over runs, as a markdown table.
Log-likelihood accuracies are deterministic: they are shown as value ± bootstrap standard error over questions.
usage: python aggregate.py --runs runs --models base talimat kts tigin mert [--expect 10]"""
import argparse, json, os, random, statistics as st
ap = argparse.ArgumentParser(); ap.add_argument("--runs", default="runs"); ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--expect", type=int, default=10)
a = ap.parse_args()
NAMES = {"arc_tr": "ARC-TR", "hellaswag_tr": "HellaSwag-TR", "piqa_tr": "PIQA-TR", "turkishmmlu": "TurkishMMLU", "belebele_tr": "Belebele (tr)", "include_tr": "INCLUDE (tr)",
         "toksuite_tr": "TokSuite (tr)", "global_piqa_tr": "Global PIQA (tr)", "mmlu": "MMLU (en, every 3rd question)"}
ROWS = [(f"chat/{k}", v, "acc") for k, v in NAMES.items()]
ROWS += [("gsm_chat/gsm8k_tr", "GSM8K-TR, chat 0-shot", "acc"), ("gsm_chat/gsm8k_en", "GSM8K, chat 0-shot", "acc"), ("gsm_4shot/gsm8k_tr", "GSM8K-TR, plain 4-shot", "acc"), ("gsm_4shot/gsm8k_en", "GSM8K, plain 4-shot", "acc"),
         ("ifeval/prompt_strict", "IFEval, prompt strict", "acc"), ("ifeval/inst_loose", "IFEval, instruction loose", "acc"), ("loops/repetitive", "Answers with repetition loops ↓", "rate"), ("loops/clean_stop", "Answers that stop cleanly", "rate")]
R = {}
for m in a.models:
    R[m] = []
    for i in range(a.expect):
        p = f"{a.runs}/{m}/run{i}.json"
        if not os.path.exists(p): raise SystemExit(f"missing {p}: refusing to report fewer than {a.expect} runs")
        d = json.load(open(p))
        q = p.replace(".json", ".ifeval.json")
        if not os.path.exists(q): raise SystemExit(f"missing {q}: run score_ifeval.py first")
        d.update(json.load(open(q))); R[m].append(d)
def table(title, rows):
    print(f"\n{title}\n"); print("| Benchmark | " + " | ".join(a.models) + " |"); print("|---" * (len(a.models) + 1) + "|")
    for r in rows: print("| " + " | ".join(r) + " |")
table(f"Mean ± standard deviation over {a.expect} runs, %", [[lab] + [(lambda x: f"{100*st.mean(x):.1f} ± {100*st.stdev(x):.1f}")([d[k][f] for d in R[m]]) for m in a.models] for k, lab, f in ROWS])
D = {m: json.load(open(f"{a.runs}/{m}/deterministic.json")) for m in a.models}
def boot(h, B=1000):
    rng = random.Random(0); n = len(h); return st.pstdev(sum(rng.choices(h, k=n)) / n for _ in range(B))
rows = []
for t, lab in NAMES.items():
    letter = t in ("turkishmmlu", "include_tr", "belebele_tr", "mmlu"); f, h = ("acc", "hits") if letter else ("acc_norm", "hits_norm")
    rows.append([lab.split(", every")[0] + (")" if "every" in lab else "") + ("" if letter else ", length-normalized")] + [f"{100*D[m]['ll/'+t][f]:.1f} ± {100*boot(D[m]['ll/'+t][h]):.1f}" for m in a.models])
for k, lab in (("ppl_tr", "Wikipedia (tr), NLL per character ↓"), ("ppl_en", "Wikipedia (en), NLL per character ↓")):
    rows.append([lab] + [f"{D[m]['ppl/'+k]['nll_per_char']:.4f}" for m in a.models])
table("Log-likelihood scoring, deterministic (± is the bootstrap standard error over questions), %", rows)
