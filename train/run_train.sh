#!/usr/bin/env bash
# Single-GPU full fine-tune of Bilge-9B (no Slurm). Needs ONE 141 GB+ GPU (H200 / B200).
#   bash train/run_train.sh data.jsonl out_dir
# Env: MODEL (default BILGEM-AI/Bilge-9B-base), MAX_LEN, MBS, GRAD_ACCUM, EPOCHS, LR, MAX_STEPS
set -euo pipefail
DATA=${1:?data jsonl or HF dataset id}; OUT=${2:-out}
HERE="$(cd "$(dirname "$0")" && pwd)"
if ! python3 -c "import torch, transformers" 2>/dev/null; then
  python3 -m venv .venv; . .venv/bin/activate; pip install "torch>=2.7" "transformers>=5" datasets accelerate numpy
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ARGS=(--data "$DATA" --out "$OUT" --model "${MODEL:-BILGEM-AI/Bilge-9B-base}"
      --max_len "${MAX_LEN:-2048}" --mbs "${MBS:-1}" --grad_accum "${GRAD_ACCUM:-16}" --epochs "${EPOCHS:-1}")
[ -n "${LR:-}" ] && ARGS+=(--lr "$LR"); [ -n "${MAX_STEPS:-}" ] && ARGS+=(--max_steps "$MAX_STEPS")
python3 "$HERE/train.py" "${ARGS[@]}"
