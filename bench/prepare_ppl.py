"""300 Turkish and 300 English Wikipedia articles for the perplexity check."""
import glob, json, os
import pandas as pd
from huggingface_hub import snapshot_download
O = os.environ.get("BENCH_DATA", "data_bench"); os.makedirs(O, exist_ok=True)
for name, pat in (("ppl_tr", "20231101.tr/*"), ("ppl_en", "20231101.en/train-00000-of-00041.parquet")):
    d = snapshot_download("wikimedia/wikipedia", repo_type="dataset", allow_patterns=pat)
    df = pd.read_parquet(sorted(glob.glob(f"{d}/{pat}"))[0]); df = df[df.text.str.len() > 3000].sample(300, random_state=0)
    with open(f"{O}/{name}.jsonl", "w", encoding="utf-8") as f:
        for t in df.text: f.write(json.dumps({"text": t[:6000]}, ensure_ascii=False) + "\n")
