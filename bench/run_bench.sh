#!/bin/bash
# usage: bash bench/run_bench.sh NAME MODEL_ID_OR_PATH   (one GPU; resumes where it stopped)
set -euo pipefail
python bench/bench.py --name "$1" --model "$2" --data data_bench --shots raw_bench/BILGEM-AI_GSM8K-TR/train_translated.json --out runs --runs 10
