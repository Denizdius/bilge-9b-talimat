"""Tokenize ChatML (loss on assistant turns only) and pack into fixed 4096 rows: ids(u32), mask(u8), pos(u16)."""
import sys, os, json, random, collections
import numpy as np
from multiprocessing import Pool
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from tokenizers import Tokenizer

TOK = os.environ.get("TOKENIZER_JSON", "Bilge-9B-base/tokenizer.json")
L = 4096; PAD = 2
tk = None
def init():
    global tk
    tk = Tokenizer.from_file(TOK)

def encode_doc(msgs):
    ids, mask = [], []
    segs = []
    for role, c in msgs:
        segs.append((f"<|im_start|>{role}\n", 0))
        segs.append((c + "<|im_end|>" if role == "assistant" else c + "<|im_end|>", 1 if role == "assistant" else 0))
        segs.append(("\n", 0))
    encs = tk.encode_batch([s for s, _ in segs], add_special_tokens=False)
    for (s, m), e in zip(segs, encs):
        ids.extend(e.ids); mask.extend([m] * len(e.ids))
    return ids, mask

def tok_chunk(lines):
    out = []; trunc = 0
    for line in lines:
        r = json.loads(line)
        ids, mask = encode_doc(r["msgs"])
        if len(ids) > L:
            ids, mask = ids[:L], mask[:L]; trunc += 1
        out.append((np.array(ids, np.uint32), np.array(mask, np.uint8), r["tag"]))
    return out, trunc

def pack(docs):
    order = sorted(range(len(docs)), key=lambda i: -len(docs[i][0]))
    rem = np.empty(0, np.int64); bins = []
    for i in order:
        n = len(docs[i][0])
        j = -1
        if len(rem):
            ok = np.flatnonzero(rem >= n)
            if len(ok): j = int(ok[0])
        if j < 0:
            rem = np.append(rem, L); bins.append([]); j = len(bins) - 1
        bins[j].append(i); rem[j] -= n
    return bins

def main(src, outdir, chunk=20000):
    os.makedirs(outdir, exist_ok=True)
    fi = open(f"{outdir}/ids.u32", "wb"); fm = open(f"{outdir}/mask.u8", "wb"); fp = open(f"{outdir}/pos.u16", "wb")
    meta = dict(rows=0, docs=0, tokens=0, trained=0, truncated=0, tag_tokens=collections.Counter())
    def lines_iter():
        buf = []
        for line in open(src, encoding="utf-8"):
            if line.strip():
                buf.append(line)
                if len(buf) == chunk: yield buf; buf = []
        if buf: yield buf
    rng = random.Random(7)
    with Pool(32, initializer=init) as pool:
        for docs_t, trunc in pool.imap(tok_chunk, lines_iter()):
            docs = docs_t; meta["truncated"] += trunc
            bins = pack(docs); rng.shuffle(bins)
            ids = np.full((len(bins), L), PAD, np.uint32); mask = np.zeros((len(bins), L), np.uint8); pos = np.zeros((len(bins), L), np.uint16)
            for b, members in enumerate(bins):
                o = 0
                for i in members:
                    d_ids, d_mask, tag = docs[i]; n = len(d_ids)
                    ids[b, o:o + n] = d_ids; mask[b, o:o + n] = d_mask; pos[b, o:o + n] = np.arange(n)
                    meta["tag_tokens"][tag] += n; o += n
                if o < L: pos[b, o:] = np.arange(L - o)
            fi.write(ids.tobytes()); fm.write(mask.tobytes()); fp.write(pos.tobytes())
            meta["rows"] += len(bins); meta["docs"] += len(docs)
            meta["tokens"] += int(sum(len(d[0]) for d in docs)); meta["trained"] += int(sum(int(d[1].sum()) for d in docs))
            print(meta["rows"], meta["docs"], flush=True)
    meta["tag_tokens"] = dict(meta["tag_tokens"]); meta["seq_len"] = L; meta["pad_id"] = PAD
    meta["pad_fraction"] = 1 - meta["tokens"] / (meta["rows"] * L)
    json.dump(meta, open(f"{outdir}/meta.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
