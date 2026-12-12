"""Score the IFEval generations of every run with lm-evaluation-harness' IFEval checker.
usage: python score_ifeval.py --runs runs --ifeval data/ifeval.jsonl"""
import argparse, glob, json, os
import nltk
for p in ("punkt", "punkt_tab"): nltk.download(p, quiet=True)
from langdetect import DetectorFactory
DetectorFactory.seed = 0   # language detection is random otherwise
from lm_eval.tasks.ifeval import utils
ap = argparse.ArgumentParser(); ap.add_argument("--runs", default="runs"); ap.add_argument("--ifeval", default="data/ifeval.jsonl")
a = ap.parse_args()
docs = {json.loads(l)["prompt"]: json.loads(l) for l in open(a.ifeval, encoding="utf-8")}
for fn in sorted(glob.glob(f"{a.runs}/*/run*.ifeval_gen.jsonl")):
    res = [utils.process_results(docs[r["prompt"]], [r["response"]]) for r in map(json.loads, open(fn, encoding="utf-8"))]
    inst = [x for r in res for x in r["inst_level_loose_acc"]]
    out = {"ifeval/prompt_strict": {"acc": sum(r["prompt_level_strict_acc"] for r in res) / len(res), "n": len(res)},
           "ifeval/inst_loose": {"acc": sum(inst) / len(inst), "n": len(inst)}}
    json.dump(out, open(fn.replace(".ifeval_gen.jsonl", ".ifeval.json"), "w"), indent=1)
    print(fn, {k: round(v["acc"], 4) for k, v in out.items()})
