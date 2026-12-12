# Bilge-9B-Talimat

Training, data-cleaning, inference and benchmark code for [Bilge-9B-Talimat](https://huggingface.co/DenizDius/Bilge-9B-Talimat), a Turkish-first chat fine-tune of [Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base). The model card (in Turkish) has the results, the dataset list and the licenses. Quantized files are in [Bilge-9B-Talimat-GGUF](https://huggingface.co/DenizDius/Bilge-9B-Talimat-GGUF).

> Built with Bilge — https://bilge.gov.tr/license
>
> Fine-tuned by Deniz on Bilge-9B-base, which was developed by TÜBİTAK BİLGEM. This is an independent community project. It is not an official TÜBİTAK or TÜBİTAK BİLGEM release, and neither has endorsed, tested or approved it.

## Chat with the model

```bash
pip install vllm openai
bash inference/serve.sh                                  # OpenAI-compatible server on port 8000
python inference/client.py "Fotosentez nedir? Basitçe açıkla."
```

Without a server: `python inference/vllm_offline.py`. Recommended settings are temperature 0.6, top_p 0.9 and no repetition penalty.

## Reproduce the benchmarks

```bash
pip install -r requirements.txt vllm
bash bench/download.sh
bash bench/run_bench.sh talimat DenizDius/Bilge-9B-Talimat
bash bench/run_bench.sh base BILGEM-AI/Bilge-9B-base
python bench/score_ifeval.py --runs runs --ifeval data_bench/ifeval.jsonl
python bench/aggregate.py --runs runs --models base talimat
```

Each model is run 10 times on one GPU and reported as mean ± standard deviation. The answer options are reshuffled, the 4-shot examples are redrawn and the sampling seed changes between runs. [bench/bench.py](bench/bench.py) describes exactly what varies. The base model is gated, so accept its license on Hugging Face and log in with `hf auth login` first.

## Rebuild the training data

```bash
TOKENIZER_JSON=/path/to/Bilge-9B-base/tokenizer.json bash data/build.sh "Bilge-9B-Talimat" "YOUR NAME"
```

| Step | File |
|---|---|
| Convert every source to one chat format | `data/norm.py` |
| Remove rows that overlap the benchmark test sets | `data/decon.py` |
| Build chat-format math with a final-answer line | `data/build_chatmath.py`, `data/build_aux.py` |
| Filter, deduplicate and balance languages | `data/merge.py` |
| Add the identity rows | `data/add_identity.py`, `data/identity_rows_extra.py` |
| Tokenize, mask and pack into 4096-token rows | `data/pack.py` |

No training data is redistributed here. The scripts download each source from its own page, and each source keeps its own license.

`data/build.sh` was assembled from the scripts that built the released data. The steps were run one by one, not through this wrapper.

## Train on one GPU

```bash
bash train/run_train.sh data.jsonl out      # one H200 (141 GB) or B200
```

[train/train.py](train/train.py) fine-tunes all 9 billion parameters on a single GPU, without LoRA, offloading or a cluster scheduler. Each line of `data.jsonl` is one conversation: `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`. `talimat_data/mix/mix_final.jsonl` from the step above works too. Only assistant tokens count towards the loss, and `out/final` is a bf16 checkpoint that vLLM can load.

Set options as environment variables: `MODEL`, `MAX_LEN` (2048), `MBS` (1), `GRAD_ACCUM` (16), `EPOCHS` (1), `LR` (1e-5) and `MAX_STEPS`.

| Memory | Size |
|---|---|
| bf16 weights and gradients | 36 GB |
| AdamW moments in fp32 | 72 GB |
| Activations and optimizer scratch space | about 10 GB |
| **Expected peak** | **about 118 GB** |

The peak is an extrapolation. We measured 34.1, 44.6 and 55.1 GB on an H100 with the model cut to 4, 8 and 12 of its 36 layers. The full model has not been trained with this script, and its speed has not been measured. Expect days per epoch on the full dataset. It does not fit an 80 GB card.

The weights stay in bf16, so each update is computed in fp32 and rounded stochastically. Otherwise steps at a learning rate of 1e-5 would be lost to rounding.

## How the released model was trained

[reference/train_fsdp2.py](reference/train_fsdp2.py) is the multi-GPU FSDP2 trainer that produced the released weights, on 128 H100 GPUs in 1 hour 23 minutes. Packed conversations can't attend to each other and positions restart for each conversation. These are the settings of that run:

```bash
torchrun --nnodes=32 --nproc_per_node=4 --rdzv_backend=c10d --rdzv_endpoint=HOST:29500 reference/train_fsdp2.py \
  --model /path/to/Bilge-9B-base --data talimat_data/packed_train --eval_data talimat_data/packed_eval --out out \
  --epochs 2 --global_rows 256 --mbs 1 --lr 1e-5 --save_every 100000 --eval_every 250 --attn sdpa --param_dtype float32 --doc_mask 1
```

That is 222,013 rows of 4096 tokens, 1,734 steps and a final eval loss of 0.839. `global_rows` has to be divisible by the number of GPUs.

## License

The code is under Apache-2.0. The model weights are under [bilge-community-1.0](https://bilge.gov.tr/license).
