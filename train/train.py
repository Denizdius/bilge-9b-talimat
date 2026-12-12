#!/usr/bin/env python3
"""Single-GPU full fine-tune of Bilge-9B (Qwen3 architecture, ChatML). No Slurm, no offload, no 8-bit tricks.

Memory recipe (9.0B params), sized for ONE 141 GB GPU (H200) or larger (B200):
  bf16 weights 18 GB + bf16 gradients 18 GB + fp32 AdamW m,v 72 GB = ~108 GB, plus activations
  and optimizer scratch: about 118 GB peak, extrapolated from runs with 4, 8 and 12 layers. Plain fp32-master AdamW would need ~144 GB before
  activations and does not fit. Because the weights are bf16, the update is applied with *stochastic rounding*
  so small steps (lr 1e-5) are not lost to bf16 rounding.
Does NOT fit 80 GB cards (A100/H100); use several GPUs with reference/train_fsdp2.py for those.

Data: a .jsonl file, one conversation per line, either
  {"msgs": [["system","..."],["user","..."],["assistant","..."]]}      (what data/build.sh writes)
  {"messages": [{"role":"user","content":"..."}, ...]}                  (OpenAI style)
or a Hugging Face dataset id with a "messages" column (use --hf_split).
Loss is computed on assistant tokens only (answer + <|im_end|>).
"""
import argparse, itertools, json, math, os, random, time
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--model", default="BILGEM-AI/Bilge-9B-base")
p.add_argument("--data", required=True)
p.add_argument("--hf_split", default=None, help="set when --data is a HF dataset id")
p.add_argument("--out", default="out")
p.add_argument("--max_len", type=int, default=2048)
p.add_argument("--mbs", type=int, default=1)
p.add_argument("--grad_accum", type=int, default=16)
p.add_argument("--epochs", type=float, default=1.0)
p.add_argument("--max_steps", type=int, default=-1, help="optimizer steps; -1 = derive from epochs")
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--warmup", type=float, default=0.03)
p.add_argument("--min_lr_frac", type=float, default=0.1)
p.add_argument("--save_every", type=int, default=0)
p.add_argument("--seed", type=int, default=1234)
p.add_argument("--attn", default="sdpa")
a = p.parse_args()
lr = a.lr
DEV = "cuda" if torch.cuda.is_available() else "cpu"
random.seed(a.seed); torch.manual_seed(a.seed)

from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(a.model)
IM_START, IM_END = tok.convert_tokens_to_ids("<|im_start|>"), tok.convert_tokens_to_ids("<|im_end|>")
assert IM_START is not None and IM_END is not None and IM_START != IM_END, "ChatML tokens not found"
PAD = tok.pad_token_id if tok.pad_token_id is not None else 2

def load_rows(path):
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line: yield json.loads(line)
    else:
        from datasets import load_dataset
        for r in load_dataset(path, split=a.hf_split or "train"): yield r

def to_msgs(r):
    m = r.get("msgs") or r.get("messages")
    return [(x[0], x[1]) if isinstance(x, (list, tuple)) else (x["role"], x["content"]) for x in m]

def encode(msgs):
    """ChatML, identical to the released chat_template.jinja; labels only on assistant turns."""
    ids, labels = [], []
    for role, content in msgs:
        head = tok.encode("<|im_start|>" + role + "\n", add_special_tokens=False)
        body = tok.encode(content.strip(), add_special_tokens=False)
        tail = tok.encode("<|im_end|>", add_special_tokens=False) + tok.encode("\n", add_special_tokens=False)
        ids += head + body + tail
        if role == "assistant":
            labels += [-100] * len(head) + body + tail[:1] + [-100] * (len(tail) - 1)
        else:
            labels += [-100] * (len(head) + len(body) + len(tail))
    return ids[: a.max_len], labels[: a.max_len]

print("tokenizing...", flush=True)
data = []
for r in load_rows(a.data):
    ids, lab = encode(to_msgs(r))
    if any(l != -100 for l in lab): data.append((np.array(ids, dtype=np.int32), np.array(lab, dtype=np.int32)))
print(f"{len(data)} usable conversations", flush=True)

def batches(epoch):
    """length-grouped batches: shuffle, then sort inside chunks of 64 micro-batches."""
    idx = list(range(len(data))); random.Random(a.seed + epoch).shuffle(idx)
    ch = a.mbs * 64
    for i in range(0, len(idx), ch):
        part = sorted(idx[i:i + ch], key=lambda j: len(data[j][0]))
        bl = [part[k:k + a.mbs] for k in range(0, len(part), a.mbs)]
        random.Random(a.seed + epoch + i).shuffle(bl)
        yield from bl

def collate(b):
    L = max(len(data[j][0]) for j in b)
    ids = torch.full((len(b), L), PAD); lab = torch.full((len(b), L), -100); att = torch.zeros((len(b), L), dtype=torch.long)
    for k, j in enumerate(b):
        x, y = data[j]
        ids[k, :len(x)] = torch.from_numpy(x); lab[k, :len(y)] = torch.from_numpy(y); att[k, :len(x)] = 1
    return ids.to(DEV), lab.to(DEV), att.to(DEV)

model = AutoModelForCausalLM.from_pretrained(a.model, attn_implementation=a.attn, dtype=torch.bfloat16).to(DEV)
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
params = [q for q in model.parameters() if q.requires_grad]

class AdamWSR(torch.optim.Optimizer):
    """AdamW with fp32 moments, bf16 weights, stochastic-rounding weight update."""
    def __init__(self, params, lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for q in g["params"]:
                if q.grad is None: continue
                st = self.state[q]
                if not st:
                    st["t"] = 0; st["m"] = torch.zeros_like(q, dtype=torch.float32); st["v"] = torch.zeros_like(q, dtype=torch.float32)
                st["t"] += 1; t = st["t"]
                gr = q.grad.float(); m, v = st["m"], st["v"]
                m.mul_(b1).add_(gr, alpha=1 - b1); v.mul_(b2).addcmul_(gr, gr, value=1 - b2)
                upd = (m / (1 - b1 ** t)) / ((v / (1 - b2 ** t)).sqrt_().add_(g["eps"]))
                x = q.float()
                if g["weight_decay"]: x.mul_(1 - g["lr"] * g["weight_decay"])
                x.add_(upd, alpha=-g["lr"])
                xi = x.view(torch.int32)
                xi.add_(torch.randint_like(xi, 0, 1 << 16)).bitwise_and_(-65536)  # stochastic rounding to bf16
                q.copy_(x.to(torch.bfloat16)); del x, xi, upd, gr
opt = AdamWSR(params, lr=lr)

n_micro = math.ceil(len(data) / a.mbs)
total = a.max_steps if a.max_steps > 0 else max(1, int(a.epochs * n_micro / a.grad_accum))
warm = max(1, int(a.warmup * total))
def lr_at(s):
    if s < warm: return lr * (s + 1) / warm
    c = 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    return lr * (a.min_lr_frac + (1 - a.min_lr_frac) * c)

def save(tag):
    d = os.path.join(a.out, tag); os.makedirs(d, exist_ok=True)
    model.save_pretrained(d, safe_serialization=True); tok.save_pretrained(d)
    print("saved", d, flush=True)

print(f"lr={lr} steps={total} tokens/step~{a.mbs * a.grad_accum * a.max_len}", flush=True)
model.train(); step = 0; t0 = time.time(); run = 0.0; ntok = 0
stream = itertools.chain.from_iterable(batches(ep) for ep in itertools.count())   # epochs back to back, step count ends it
while step < total:
    window = [collate(b) for b in itertools.islice(stream, a.grad_accum)]
    n_win = sum((lab[:, 1:] != -100).sum().item() for _, lab, _ in window)        # every trained token in the step weighs the same
    for ids, lab, att in window:
        logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float(); tgt = lab[:, 1:]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100, reduction="sum")
        (loss / n_win).backward()
        run += loss.item(); del logits, loss
    ntok += n_win
    now = lr_at(step)
    for g in opt.param_groups: g["lr"] = now
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); opt.zero_grad(set_to_none=True); step += 1
    if step % 5 == 0 or step in (1, total):
        mem = torch.cuda.max_memory_allocated() / 1e9 if DEV == "cuda" else 0
        print(f"step {step}/{total} loss {run / ntok:.4f} gnorm {gn:.2f} lr {now:.2e} {(time.time() - t0) / step:.1f}s/step peak_mem {mem:.1f}GB", flush=True)
        run = 0.0; ntok = 0
    if a.save_every > 0 and step % a.save_every == 0: save(f"step_{step}")
save("final")
print("done", flush=True)
