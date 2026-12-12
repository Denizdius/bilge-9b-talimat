import os
from huggingface_hub import snapshot_download
R=os.path.abspath(os.environ.get("TALIMAT_DATA", "talimat_data")) + "/raw"
jobs=[
("AlicanKiraz0/Turkce-Atlas-Instruct",None),("MarulAI/Marul-SFT-TR",["*.jsonl"]),("serhatkagans/turkish-chat-sft-v4",["data/*"]),
("cisimcik/turkish-chat-max-25k",["data/*"]),("AlicanKiraz0/Turkish-SFT-Dataset-v1.0",["*.jsonl"]),("AlicanKiraz0/Turkish-CoT-Instruct-Dataset",["*.jsonl"]),
("ituperceptron/turkish-math-186k",["*.parquet"]),("ituperceptron/turkish-general-reasoning-28k",["*.parquet"]),
("allenai/tulu-3-sft-mixture",["data/*"]),
("HuggingFaceTB/smoltalk2",["SFT/smoltalk_smollm3_smol_magpie_ultra_no_think-*","SFT/smoltalk_smollm3_systemchats_30k_no_think-*","SFT/smoltalk_smollm3_smol_summarize_no_think-*","SFT/smoltalk_smollm3_smol_rewrite_no_think-*","SFT/OpenHermes_2.5_no_think-*"]),
("bezir/turkish_exam_instructions",["data/*"]),("yeniguno/turkish-university-entrance-exam-questions",["data/*"]),("husnu/tquad2",["*.json"]),
# decontamination test sets
("meta-math/MetaMathQA",["*.json"]),
("facebook/belebele",["data/*tur*","*tur_Latn*","*.parquet"]),("CohereLabs/include-base-44",None),("cais/mmlu",["all/test*","all/validation*"]),
("openai/gsm8k",None),("google/IFEval",None),("AYueksel/TurkishMMLU",None),("malhajar/arc-tr",None),("malhajar/hellaswag-tr",None),("malhajar/gsm8k-tr",None),
]
for rid,pat in jobs:
    try:
        p=snapshot_download(rid,repo_type="dataset",local_dir=f"{R}/{rid.replace('/','__')}",allow_patterns=pat)
        print("DONE",rid,flush=True)
    except Exception as e: print("FAIL",rid,str(e)[:200],flush=True)
print("ALLDONE")
