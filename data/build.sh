#!/bin/bash
# Rebuild the SFT data end to end. Needs about 100 GB of disk and TOKENIZER_JSON pointing at the base model's tokenizer.json.
# usage: TALIMAT_DATA=/path/to/workdir TOKENIZER_JSON=/path/tokenizer.json bash data/build.sh "Bilge-9B-Talimat" "FINE-TUNER NAME"
set -euo pipefail
export TALIMAT_DATA="${TALIMAT_DATA:-$PWD/talimat_data}"; D="$(cd "$(dirname "$0")" && pwd)"; W="$TALIMAT_DATA"
python "$D/download.py"; python "$D/download_decon.py"        # training sources, benchmark test sets
python "$D/norm.py"                                           # one chat format, invalid / identity / language checks
python "$D/decon.py"                                          # drop rows sharing a 10-gram with a benchmark question
python "$D/build_chatmath.py"; python "$D/build_aux.py"       # chat-format math, worked solutions
TR_MULT=2.5 MATH_KEEP=0.8 EN_KEEP=0.55 python "$D/merge.py"   # cleaning filters, dedup, language balance
python "$D/add_identity.py" "$W/mix" "$1" "$2"                # identity rows, final source drops
python "$D/pack.py" "$W/mix/mix_final.jsonl" "$W/packed_train"
python "$D/pack.py" "$W/mix/eval_holdout.jsonl" "$W/packed_eval"
