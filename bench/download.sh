#!/bin/bash
# Download the benchmark sets and convert them to one format (data_bench/).
set -euo pipefail
export BENCH_RAW=raw_bench BENCH_DATA=data_bench
for r in BILGEM-AI/GSM8K-TR BILGEM-AI/Hellaswag-TR BILGEM-AI/ARC-Challenge-TR BILGEM-AI/PIQA-TR AYueksel/TurkishMMLU facebook/belebele CohereLabs/include-base-44 \
         toksuite/toksuite_turkish mrlbenchmarks/global-piqa-nonparallel cais/mmlu openai/gsm8k google/IFEval; do
  hf download --repo-type dataset "$r" --local-dir "$BENCH_RAW/$(echo "$r" | tr / _)"
done
python bench/prepare_data.py; python bench/make_prompts.py; python bench/prepare_ppl.py
