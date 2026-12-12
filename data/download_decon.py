import os
from huggingface_hub import snapshot_download, HfApi
R=os.path.abspath(os.environ.get("TALIMAT_DATA", "talimat_data")) + "/raw_test"
api=HfApi()
ids=["mrlbenchmarks/global-piqa-parallel","BILGEM-AI/PIQA-TR","toksuite/toksuite_turkish","allenai/ai2_arc","Rowan/hellaswag","google/IFEval","openai/gsm8k","AYueksel/TurkishMMLU","malhajar/arc-tr","malhajar/hellaswag-tr","malhajar/gsm8k-tr","facebook/belebele","CohereLabs/include-base-44","cais/mmlu"]
try:
    ids+= [d.id for d in api.list_datasets(author="BILGEM-AI",limit=50)]
except Exception as e: print("list fail",e)
print(ids,flush=True)
for rid in dict.fromkeys(ids):
    pat=None
    if rid=="cais/mmlu": pat=["all/test*","all/validation*"]
    if rid=="facebook/belebele": pat=["data/*tur*","data/*eng*","*.parquet"]
    try:
        snapshot_download(rid,repo_type="dataset",local_dir=f"{R}/{rid.replace('/','__')}",allow_patterns=pat); print("DONE",rid,flush=True)
    except Exception as e: print("FAIL",rid,str(e)[:160],flush=True)
print("ALLDONE")
