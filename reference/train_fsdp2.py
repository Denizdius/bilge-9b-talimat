"""Full-parameter SFT of Bilge-9B with plain PyTorch FSDP2 on pre-packed 4096-token rows.
Rows come from pack.py (ids u32, mask u8 = assistant-token loss mask, pos u16 = per-document positions)."""
import os, sys, json, time, math, shutil, argparse
import numpy as np, torch, torch.distributed as dist, torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict, get_model_state_dict, StateDictOptions
from transformers import AutoModelForCausalLM

p = argparse.ArgumentParser()
p.add_argument("--model", required=True); p.add_argument("--data", required=True); p.add_argument("--eval_data", default=None)
p.add_argument("--out", required=True); p.add_argument("--epochs", type=float, default=2.0)
p.add_argument("--global_rows", type=int, default=256); p.add_argument("--mbs", type=int, default=1)
p.add_argument("--lr", type=float, default=1.5e-5); p.add_argument("--min_lr_frac", type=float, default=0.1)
p.add_argument("--warmup_frac", type=float, default=0.03); p.add_argument("--wd", type=float, default=0.0)
p.add_argument("--max_steps", type=int, default=0, help="override total steps (smoke test); schedule is built for this length")
p.add_argument("--save_every", type=int, default=500); p.add_argument("--eval_every", type=int, default=250)
p.add_argument("--attn", default="sdpa"); p.add_argument("--seed", type=int, default=1234)
p.add_argument("--param_dtype", default="float32"); p.add_argument("--doc_mask", type=int, default=1); p.add_argument("--keep_ckpt", type=int, default=1); p.add_argument("--no_final_export", action="store_true")
a = p.parse_args()

rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"]); lrank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(lrank); dist.init_process_group("nccl", device_id=torch.device("cuda", lrank))
mesh = init_device_mesh("cuda", (world,))
gloo_pg = dist.new_group(backend="gloo")
L = 4096
def log(*x):
    if rank == 0: print(time.strftime("%H:%M:%S"), *x, flush=True)

def open_data(d):
    n = os.path.getsize(f"{d}/ids.u32") // 4 // L
    return (np.memmap(f"{d}/ids.u32", np.uint32, "r", shape=(n, L)), np.memmap(f"{d}/mask.u8", np.uint8, "r", shape=(n, L)),
            np.memmap(f"{d}/pos.u16", np.uint16, "r", shape=(n, L)))
ids_m, mask_m, pos_m = open_data(a.data); R = len(ids_m)
G = a.global_rows; assert G % (world * a.mbs) == 0, (G, world, a.mbs)
steps_per_epoch = R // G
total_steps = a.max_steps or int(steps_per_epoch * a.epochs)
log(f"rows={R} global_rows={G} ({G*L/1e6:.2f}M tok/step) steps/epoch={steps_per_epoch} total_steps={total_steps} world={world}")

def batch(rows):
    rows = np.sort(rows)
    ids = torch.from_numpy(ids_m[rows].astype(np.int64)); m = torch.from_numpy(mask_m[rows].astype(np.bool_)); pos = torch.from_numpy(pos_m[rows].astype(np.int64))
    lab = torch.where(m, ids, torch.full_like(ids, -100))
    lab = torch.cat([lab[:, 1:], torch.full_like(lab[:, :1], -100)], 1)  # next-token labels
    return ids.cuda(non_blocking=True), pos.cuda(non_blocking=True), lab.cuda(non_blocking=True)

# ---------------- model ----------------
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.param_dtype), attn_implementation=a.attn, low_cpu_mem_usage=True)
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
log(f"loaded in {time.time()-t0:.0f}s, attn={a.attn}")
mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
inner = model.model
inner.embed_tokens.cuda(); inner.norm.cuda(); inner.rotary_emb.cuda(); model.lm_head.cuda()
for layer in inner.layers:
    layer.cuda(); fully_shard(layer, mesh=mesh, mp_policy=mp)
fully_shard(inner.embed_tokens, mesh=mesh, mp_policy=mp); fully_shard(inner.norm, mesh=mesh, mp_policy=mp)
import torch.nn as nn
class Net(nn.Module):
    def __init__(self, hf): super().__init__(); self.hf = hf
    def forward(self, ids, pos, lab):
        if a.doc_mask:  # block-diagonal causal mask: documents packed in a row cannot attend to each other
            doc = (pos == 0).cumsum(1); T = ids.size(1)
            mask = ((doc[:, :, None] == doc[:, None, :]) & torch.ones(T, T, dtype=torch.bool, device=ids.device).tril())[:, None]
            h = self.hf.model(input_ids=ids, position_ids=pos, attention_mask=mask).last_hidden_state
        else:
            h = self.hf.model(input_ids=ids, position_ids=pos).last_hidden_state
        h = h.reshape(-1, h.size(-1)); lab = lab.reshape(-1); sel = lab != -100
        hfull = h; tot = h.float().sum() * 0.0; h, lab = h[sel], lab[sel]
        if h.size(0) == 0: tot = tot + self.hf.lm_head(hfull[:1]).float().sum() * 0.0  # keep lm_head in graph so every rank joins same collectives
        for i in range(0, h.size(0), 2048):
            tot = tot + checkpoint(_ce_chunk, h[i:i + 2048], lab[i:i + 2048], use_reentrant=False)
        return tot
from torch.utils.checkpoint import checkpoint
def _ce_chunk(hc, lc): return F.cross_entropy(net.hf.lm_head(hc).float(), lc, reduction="sum")
net = Net(model); fully_shard(net, mesh=mesh, mp_policy=mp)
hf_model = model; model = net
model.train()
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=a.wd, fused=True)
log(f"sharded; gpu mem {torch.cuda.memory_allocated()/1e9:.1f} GB")

def lr_at(s):
    w = max(1, int(a.warmup_frac * total_steps))
    if s < w: return a.lr * (s + 1) / w
    pr = (s - w) / max(1, total_steps - w)
    return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * pr)))

# ---------------- checkpoint / resume ----------------
os.makedirs(a.out, exist_ok=True)
def ckpt_dirs(): return sorted(d for d in os.listdir(a.out) if d.startswith("step_") and os.path.exists(f"{a.out}/{d}/DONE"))
start = 0
cd = ckpt_dirs()
if cd:
    d = f"{a.out}/{cd[-1]}"
    msd, osd = get_state_dict(model, opt)
    dcp.load({"model": msd, "optim": osd}, checkpoint_id=d, process_group=gloo_pg)
    set_state_dict(model, opt, model_state_dict=msd, optim_state_dict=osd)
    start = json.load(open(f"{d}/meta.json"))["step"]; log(f"resumed from {d} at step {start}")

def save(step):
    d = f"{a.out}/step_{step:06d}"; t = time.time()
    msd, osd = get_state_dict(model, opt)
    torch.cuda.empty_cache(); dcp.save({"model": msd, "optim": osd}, checkpoint_id=d, process_group=gloo_pg)
    dist.barrier()
    if rank == 0:
        json.dump({"step": step}, open(f"{d}/meta.json", "w")); open(f"{d}/DONE", "w").write("ok")
        for old in ckpt_dirs()[:-a.keep_ckpt]: shutil.rmtree(f"{a.out}/{old}", ignore_errors=True)
    dist.barrier(); log(f"checkpoint step {step} saved in {time.time()-t:.0f}s")

def ce_sum(ids, pos, lab): return net(ids, pos, lab)
def forward_loss(ids, pos, lab, ntok): return ce_sum(ids, pos, lab) / ntok

@torch.no_grad()
def evaluate():
    if not a.eval_data: return None
    e_ids, e_mask, e_pos = open_data(a.eval_data); n = (len(e_ids) // (world * a.mbs)) * world * a.mbs
    tot = torch.zeros(2, device="cuda")
    model.eval()
    for i in range(rank * a.mbs, n, world * a.mbs):
        rows = np.arange(i, i + a.mbs)
        ids = torch.from_numpy(e_ids[rows].astype(np.int64)).cuda(); pos = torch.from_numpy(e_pos[rows].astype(np.int64)).cuda()
        m = torch.from_numpy(e_mask[rows].astype(np.bool_)).cuda()
        lab = torch.cat([torch.where(m, ids, torch.full_like(ids, -100))[:, 1:], torch.full_like(ids[:, :1], -100)], 1)
        tot[0] += ce_sum(ids, pos, lab); tot[1] += (lab != -100).sum()
    dist.all_reduce(tot); model.train()
    return (tot[0] / tot[1]).item()

# ---------------- train ----------------
def epoch_perm(ep): return np.random.default_rng(a.seed + ep).permutation(R)
per_rank = G // world
t_run = time.time(); tok_run = 0
for step in range(start, total_steps):
    ep, k = divmod(step, steps_per_epoch)
    rows_g = epoch_perm(ep)[k * G:(k + 1) * G]
    mine = rows_g[rank * per_rank:(rank + 1) * per_rank]
    ntok = torch.tensor([float(mask_m[np.sort(mine)].sum())], device="cuda"); dist.all_reduce(ntok); ntok = ntok.item()
    for g in opt.param_groups: g["lr"] = lr_at(step)
    ts = time.time(); loss_acc = torch.zeros((), device="cuda")
    nmb = per_rank // a.mbs
    for mb in range(nmb):
        ids, pos, lab = batch(mine[mb * a.mbs:(mb + 1) * a.mbs])
        model.set_requires_gradient_sync(mb == nmb - 1)
        loss = forward_loss(ids, pos, lab, ntok)
        if step == start and mb == 0:
            log(f"DIAG after fwd: alloc {torch.cuda.memory_allocated()/1e9:.1f}GB peak {torch.cuda.max_memory_allocated()/1e9:.1f}GB gc_flag={getattr(hf_model.model.layers[0], 'gradient_checkpointing', None)} training={hf_model.model.layers[0].training} cls={type(hf_model.model.layers[0]).__mro__[:3]}")
        (loss * world).backward()
        if step == start and mb == 0:
            log(f"DIAG after bwd: alloc {torch.cuda.memory_allocated()/1e9:.1f}GB peak {torch.cuda.max_memory_allocated()/1e9:.1f}GB")          # FSDP averages grads over ranks, so scale back to a global-token mean
        loss_acc += loss.detach()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    dist.all_reduce(loss_acc); torch.cuda.synchronize(); dt = time.time() - ts
    tok_run += G * L
    if rank == 0:
        print(f"{time.strftime('%H:%M:%S')} step {step+1}/{total_steps} ep {ep} loss {loss_acc.item():.4f} gnorm {gn.item():.2f} lr {lr_at(step):.2e} "
              f"{dt:.1f}s/step {G*L/dt/world:.0f} tok/s/gpu (padded) mem {torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
    if a.eval_data and (step + 1) % a.eval_every == 0:
        log(f"eval_loss {evaluate():.4f} at step {step+1}")
    if (step + 1) % a.save_every == 0 and step + 1 < total_steps: save(step + 1)

if a.eval_data: log(f"final eval_loss {evaluate():.4f}")
save(total_steps)
if not a.no_final_export:
    sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        sd = {k: v.to(torch.bfloat16) for k, v in sd.items()}
        outd = f"{a.out}/final_hf"; os.makedirs(outd, exist_ok=True)
        sd = {k[3:] if k.startswith("hf.") else k: v for k, v in sd.items()}
        hf_model.save_pretrained(outd, state_dict=sd, safe_serialization=True)
        for f in os.listdir(a.model):
            if f.startswith("tokenizer") or f.startswith("chat_template") or f in ("generation_config.json", "special_tokens_map.json"):
                shutil.copy(f"{a.model}/{f}", outd)
        gc = json.load(open(f"{outd}/generation_config.json")); gc["repetition_penalty"] = 1.0
        json.dump(gc, open(f"{outd}/generation_config.json", "w"), indent=2)
        cdir = os.path.join(os.path.dirname(os.path.abspath(a.data)), "chat_template.jinja")
        if os.path.exists(cdir): shutil.copy(cdir, f"{outd}/chat_template.jinja")
        log(f"exported bf16 HF model to {outd} (repetition_penalty set to 1.0, ChatML chat_template.jinja added)")
dist.barrier(); dist.destroy_process_group()
