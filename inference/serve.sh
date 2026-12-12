#!/bin/bash
# OpenAI-compatible server on http://localhost:8000/v1 (about 18 GB of weights in bf16; a 24 GB GPU is enough)
exec vllm serve "${1:-DenizDius/Bilge-9B-Talimat}" --served-model-name talimat --dtype bfloat16 --max-model-len 8192
