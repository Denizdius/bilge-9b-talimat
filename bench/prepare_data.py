"""Convert all benchmarks to unified jsonl. MC rows: {task,id,ctx,choices,gold,group}; gen rows: {task,id,question,answer}"""
import json,glob,os,ast,re,pandas as pd
D=os.environ.get("BENCH_RAW","raw"); O=os.environ.get("BENCH_DATA","data"); os.makedirs(O,exist_ok=True)
def dump(name,rows):
    with open(f"{O}/{name}.jsonl","w") as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    print(name,len(rows))
L="ABCDEFGH"
# ARC-TR
a=json.load(open(f"{D}/BILGEM-AI_ARC-Challenge-TR/ARC-Challenge-TR.json"))
dump("arc_tr",[dict(task="arc_tr",id=x["id"],ctx=x["question translated"],choices=x["choices translated"]["text"],gold=x["choices translated"]["label"].index(x["answerKey"])) for x in a])
# HellaSwag-TR
h=json.load(open(f"{D}/BILGEM-AI_Hellaswag-TR/HellaSwag-TR.json")); rows=[]
for x in h:
    ch=x["choices"]; ch=ast.literal_eval(ch) if isinstance(ch,str) else ch
    labs=[c["label"] for c in ch]; rows.append(dict(task="hellaswag_tr",id=x["id"],ctx=x["question"],choices=[c["text"] for c in ch],gold=labs.index(x["answer"])))
dump("hellaswag_tr",rows)
# PIQA-TR (validation split of BILGEM file, matches 'PIQA-TR' benchmark; train rows are also translated -> report validation only)
p=json.load(open(f"{D}/BILGEM-AI_PIQA-TR/PIQA-TR.json"))
dump("piqa_tr",[dict(task="piqa_tr",id=f"v{i}",ctx=x["goal_tr"],choices=[x["sol1_tr"],x["sol2_tr"]],gold=x["label"]) for i,x in enumerate(p["validation"])])
# GSM8K-TR
g=json.load(open(f"{D}/BILGEM-AI_GSM8K-TR/test_translated.json"))["data"]
dump("gsm8k_tr",[dict(task="gsm8k_tr",id=f"g{i}",question=x["question translated"],answer=x["answer"].split("####")[-1].strip().replace(",","")) for i,x in enumerate(g)])
g=[json.loads(l) for l in open(glob.glob(f"{D}/openai_gsm8k/main/test*.jsonl")[0])] if glob.glob(f"{D}/openai_gsm8k/main/test*.jsonl") else pd.read_parquet(glob.glob(f"{D}/openai_gsm8k/main/test*.parquet")[0]).to_dict("records")
dump("gsm8k_en",[dict(task="gsm8k_en",id=f"g{i}",question=x["question"],answer=x["answer"].split("####")[-1].strip().replace(",","")) for i,x in enumerate(g)])
# TurkishMMLU
rows=[]
for fn in sorted(glob.glob(f"{D}/AYueksel_TurkishMMLU/test/*.json")):
    sub=os.path.basename(fn)[12:-5]
    for i,x in enumerate(json.load(open(fn))):
        ans=x["answer"]; gold=L.index(ans) if isinstance(ans,str) else int(ans)
        rows.append(dict(task="turkishmmlu",id=f"{sub}-{i}",group=sub,ctx=x["question"],choices=list(x["choices"]),gold=gold))
dump("turkishmmlu",rows)
# Belebele tur_Latn
rows=[]
for i,l in enumerate(open(f"{D}/facebook_belebele/data/tur_Latn.jsonl")):
    x=json.loads(l); rows.append(dict(task="belebele_tr",id=f"b{i}",passage=x["flores_passage"],ctx=x["question"],choices=[x[f"mc_answer{k}"] for k in "1234"],gold=int(x["correct_answer_num"])-1))
dump("belebele_tr",rows)
# INCLUDE Turkish
df=pd.read_parquet(f"{D}/CohereLabs_include-base-44/Turkish/test-00000-of-00001.parquet")
dump("include_tr",[dict(task="include_tr",id=f"i{i}",group=r["subject"],ctx=r["question"],choices=[r[f"option_{c}"] for c in "abcd"],gold=int(r["answer"])) for i,r in df.iterrows()])
# TokSuite TR
rows=[]
for fn in sorted(glob.glob(f"{D}/toksuite_toksuite_turkish/*/test*.parquet")):
    cfg=fn.split("/")[-2].replace("toksuite_turkish_","")
    for _,r in pd.read_parquet(fn).iterrows(): rows.append(dict(task="toksuite_tr",id=f"{cfg}-{r['id']}",group=cfg,ctx=r["question"],choices=list(r["choices"]),gold=int(r["answer"])))
dump("toksuite_tr",rows)
# Global PIQA tur
df=pd.read_csv(glob.glob(f"{D}/mrlbenchmarks_global-piqa-nonparallel/data/nonparallel_tur_latn.tsv")[0],sep="\t")
dump("global_piqa_tr",[dict(task="global_piqa_tr",id=str(r["example_id"]),ctx=r["prompt"],choices=[r["solution0"],r["solution1"]],gold=int(r["label"])) for _,r in df.iterrows()])
# MMLU (en) test
rows=[]
for fn in sorted(glob.glob(f"{D}/cais_mmlu/*/test-*.parquet")):
    sub=fn.split("/")[-2]
    if sub in("all","auxiliary_train"): continue
    for i,r in pd.read_parquet(fn).iterrows(): rows.append(dict(task="mmlu",id=f"{sub}-{i}",group=sub,ctx=r["question"],choices=list(r["choices"]),gold=int(r["answer"])))
dump("mmlu",rows)
# IFEval prompts
dump("ifeval",[json.loads(l) for l in open(f"{D}/google_IFEval/ifeval_input_data.jsonl")])
