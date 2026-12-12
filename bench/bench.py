"""Repeated-run benchmark for Bilge-9B chat fine-tunes (vLLM, one GPU).

What changes between runs, so that the standard deviation means something:
  chat_mc     greedy; the order of the answer options is reshuffled in every run
  gsm_4shot   greedy; a different random draw of 4 training examples in every run
  gsm_chat    sampled (temperature 0.6, top_p 0.9) with seed = run
  ifeval      sampled, same settings (generations are scored by score_ifeval.py)
  loops       sampled, same settings; repetition and clean-stop rate on 81 Turkish prompts
Log-likelihood scores and perplexity are deterministic, so they are computed once, and
aggregate.py reports a bootstrap standard error over questions for the accuracies.

Finished runs are skipped, so an interrupted job can simply be resubmitted.
"""
import argparse, json, math, os, random, re, time
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--data", required=True, help="folder with the normalized *.jsonl benchmark files")
ap.add_argument("--shots", required=True, help="GSM8K-TR train_translated.json, source of the 4-shot examples")
ap.add_argument("--out", required=True)
ap.add_argument("--runs", type=int, default=10)
ap.add_argument("--first_run", type=int, default=0)
ap.add_argument("--limit", type=int, default=0, help="first N rows of each set (smoke test)")
ap.add_argument("--temperature", type=float, default=0.6)
ap.add_argument("--top_p", type=float, default=0.9)
ap.add_argument("--maxlen", type=int, default=4096)
ap.add_argument("--skip_ll", action="store_true")
a = ap.parse_args()
OUT = f"{a.out}/{a.name}"
os.makedirs(OUT, exist_ok=True)

tok = AutoTokenizer.from_pretrained(a.model)
llm = LLM(a.model, dtype="bfloat16", max_model_len=a.maxlen, gpu_memory_utilization=0.9, enable_prefix_caching=True, seed=0)
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
STOPS = [t for t in {IM_END, tok.eos_token_id} if t is not None and t >= 0]
L = "ABCDEFGH"
LETTER = {"turkishmmlu", "include_tr", "belebele_tr", "mmlu"}
MC = ["arc_tr", "hellaswag_tr", "piqa_tr", "turkishmmlu", "belebele_tr", "include_tr", "toksuite_tr", "global_piqa_tr", "mmlu"]
# Options that point at other options or at a position must stay where they are.
FIXED = re.compile(r"\b[A-E]\s*(?:ve|veya|and|or|,|&)\s*[A-E]\b|hepsi|hiçbiri|yukarıdaki|all of the|none of the|both of|\babove\b", re.I)


def load(n):
    with open(f"{a.data}/{n}.jsonl", encoding="utf-8") as f:
        r = [json.loads(l) for l in f]
    return r[:a.limit] if a.limit else r


def chat(q):
    msgs = [{"role": "user", "content": q}]
    if getattr(tok, "chat_template", None):
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    else:
        s = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"  # base model ships no template
    # Send token ids: <|im_start|> is also the BOS token, so a rendered string would get a second one.
    return {"prompt_token_ids": enc(s)}


def enc(s):
    return tok(s, add_special_tokens=False)["input_ids"]


def letter_prompt(r, choices):
    en = r["task"] == "mmlu"
    p = "The following is a multiple choice question. Answer with the letter of the correct option.\n\n" if en else "Aşağıdaki çoktan seçmeli soruyu cevaplayın.\n\n"
    if "passage" in r:
        p += "Metin: " + r["passage"] + "\n"
    p += ("Question: " if en else "Soru: ") + r["ctx"] + "\n"
    return p + "".join(f"{L[i]}. {c}\n" for i, c in enumerate(choices))


def shuffled(r, run):
    n = len(r["choices"])
    order = list(range(n))
    if not any(FIXED.search(str(c)) for c in r["choices"]):
        random.Random(f"{run}|{r['task']}|{r['id']}").shuffle(order)
    return [r["choices"][i] for i in order], order.index(r["gold"])


def chat_mc(run):
    res = {}
    for t in MC:
        rows = load(t)
        if t == "mmlu" and not a.limit:
            rows = rows[::3]
        prompts, golds = [], []
        for r in rows:
            ch, g = shuffled(r, run)
            golds.append(g)
            if t in LETTER:
                q = letter_prompt(r, ch) + ("\nAnswer with only the letter." if t == "mmlu" else "\nYalnızca doğru seçeneğin harfini yazın.")
            else:
                q = ("Aşağıdaki metnin en uygun devamını seçin.\n\n" + r["ctx"] if t == "hellaswag_tr" else "Soru: " + r["ctx"]) + "\n"
                q += "".join(f"{L[i]}. {c}\n" for i, c in enumerate(ch)) + "\nYalnızca doğru seçeneğin harfini yazın."
            prompts.append(chat(q))
        outs = llm.generate(prompts, SamplingParams(max_tokens=8, temperature=0, stop_token_ids=STOPS), use_tqdm=False)
        ok = bad = 0
        for g, o in zip(golds, outs):
            m = re.search(r"\b([A-H])\b", o.outputs[0].text.strip().upper()[:12])
            if not m:
                bad += 1
            else:
                ok += L.index(m.group(1)) == g
        res[f"chat/{t}"] = {"acc": ok / len(rows), "unparsed": bad / len(rows), "n": len(rows)}
    return res


def lastnum(s):
    m = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return m[-1] if m else None


def eqnum(p, g):
    try:
        return p is not None and abs(float(p) - float(g)) < 1e-4
    except ValueError:
        return False


def gsm(run, sp):
    with open(a.shots, encoding="utf-8") as f:
        train = json.load(f)["data"]
    shots = random.Random(f"shots|{run}").sample(train, 4)
    pre = "".join(f"Soru: {x['question translated']}\nCevap: {x['answer translated']}\n\n" for x in shots)
    res = {}
    for t in ("gsm8k_tr", "gsm8k_en"):
        rows = load(t)
        outs = llm.generate([pre + f"Soru: {r['question']}\nCevap:" for r in rows],
                            SamplingParams(max_tokens=400, temperature=0, stop=["\n\nSoru:", "Soru:"], stop_token_ids=STOPS), use_tqdm=False)
        c = sum(eqnum(lastnum(o.outputs[0].text.split("####")[-1]), r["answer"]) for r, o in zip(rows, outs))
        res[f"gsm_4shot/{t}"] = {"acc": c / len(rows), "n": len(rows)}
        ins = "Adım adım çöz ve son satırda yalnızca 'Cevap: <sayı>' biçiminde sonucu yaz.\n\n" if t == "gsm8k_tr" else "Solve step by step and end with a final line 'Answer: <number>'.\n\n"
        outs = llm.generate([chat(ins + r["question"]) for r in rows], sp(768), use_tqdm=False)
        c = trunc = 0
        for r, o in zip(rows, outs):
            txt = o.outputs[0].text
            trunc += o.outputs[0].finish_reason == "length"
            m = re.findall(r"(?:Cevap|Answer)\s*[:：]\s*\**\s*\$?\s*(-?[\d,\.]+)", txt)
            p = m[-1].rstrip(".").replace(",", "") if m else lastnum(txt)
            c += eqnum(p, r["answer"])
        res[f"gsm_chat/{t}"] = {"acc": c / len(rows), "n": len(rows), "truncated": trunc / len(rows)}
    return res


def ifeval(run, sp):
    rows = load("ifeval")
    outs = llm.generate([chat(r["prompt"]) for r in rows], sp(1024), use_tqdm=False)
    with open(f"{OUT}/run{run}.ifeval_gen.jsonl", "w", encoding="utf-8") as f:
        for r, o in zip(rows, outs):
            f.write(json.dumps({"prompt": r["prompt"], "response": o.outputs[0].text, "finish": o.outputs[0].finish_reason}, ensure_ascii=False) + "\n")
    return {"ifeval/truncated": {"rate": sum(o.outputs[0].finish_reason == "length" for o in outs) / len(outs), "n": len(rows)}}


def loops(run, sp):
    rows = load("judge_prompts")
    outs = llm.generate([chat(r["prompt"]) for r in rows], sp(768), use_tqdm=False)
    stop = rep = 0
    with open(f"{OUT}/run{run}.loops_gen.jsonl", "w", encoding="utf-8") as f:
        for r, o in zip(rows, outs):
            x = o.outputs[0]
            w = x.text.split()
            rp = 1 - len(set(zip(w, w[1:], w[2:]))) / max(1, len(w) - 2) if len(w) > 10 else 0
            stop += x.finish_reason == "stop"
            rep += rp > 0.3
            f.write(json.dumps({**r, "response": x.text, "finish": x.finish_reason, "trigram_rep": rp}, ensure_ascii=False) + "\n")
    return {"loops/repetitive": {"rate": rep / len(rows), "n": len(rows)}, "loops/clean_stop": {"rate": stop / len(rows), "n": len(rows)}}


def loglik(pairs):
    reqs, ks = [], []
    for c, x in pairs:
        ci, fi = enc(c), enc(c + x)
        n = len(ci)
        while n > 0 and fi[:n] != ci[:n]:
            n -= 1
        reqs.append({"prompt_token_ids": fi[-a.maxlen + 1:]})
        ks.append(len(fi) - n)
    outs = llm.generate(reqs, SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0), use_tqdm=False)
    return [sum(o.prompt_logprobs[i][o.prompt_token_ids[i]].logprob for i in range(len(o.prompt_logprobs) - k, len(o.prompt_logprobs))) for o, k in zip(outs, ks)]


def deterministic():
    res = {}
    for t in MC:
        rows, pairs = load(t), []
        for r in rows:
            if t in LETTER:
                c, xs = letter_prompt(r, r["choices"]) + ("Answer:" if t == "mmlu" else "Cevap:"), [" " + L[i] for i in range(len(r["choices"]))]
            else:
                c, xs = ("Soru: " + r["ctx"] + "\nCevap:" if t in ("arc_tr", "piqa_tr") else r["ctx"]), [" " + x for x in r["choices"]]
            pairs += [(c, x) for x in xs]
        sc, k, hit, hitn = loglik(pairs), 0, [], []
        for r in rows:
            n = len(r["choices"])
            s = sc[k:k + n]
            k += n
            hit.append(int(max(range(n), key=lambda i: s[i]) == r["gold"]))
            hitn.append(int(max(range(n), key=lambda i: s[i] / (1 if t in LETTER else max(1, len(r["choices"][i])))) == r["gold"]))
        res[f"ll/{t}"] = {"acc": sum(hit) / len(hit), "acc_norm": sum(hitn) / len(hitn), "n": len(rows), "hits": hit, "hits_norm": hitn}
    for nm in ("ppl_tr", "ppl_en"):
        docs = [r["text"] for r in load(nm)]
        reqs = [{"prompt_token_ids": enc(d)[:1024]} for d in docs]
        outs = llm.generate(reqs, SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0), use_tqdm=False)
        lp = [o.prompt_logprobs[i][o.prompt_token_ids[i]].logprob for o in outs for i in range(1, len(o.prompt_logprobs))]
        chars = sum(len(tok.decode(r["prompt_token_ids"])) for r in reqs)
        res[f"ppl/{nm}"] = {"ppl": math.exp(-sum(lp) / len(lp)), "nll_per_char": -sum(lp) / chars, "tokens": len(lp)}
    return res


def write(path, obj):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)


t0 = time.time()
if not a.skip_ll and not os.path.exists(f"{OUT}/deterministic.json"):
    write(f"{OUT}/deterministic.json", deterministic())
    print("deterministic done", round(time.time() - t0), "s", flush=True)
for run in range(a.first_run, a.first_run + a.runs):
    path = f"{OUT}/run{run}.json"
    if os.path.exists(path):
        print("skip run", run, flush=True)
        continue
    sp = lambda n: SamplingParams(max_tokens=n, temperature=a.temperature, top_p=a.top_p, repetition_penalty=1.0, seed=run, stop_token_ids=STOPS)
    res = {"_settings": {"run": run, "temperature": a.temperature, "top_p": a.top_p, "repetition_penalty": 1.0, "model": a.name}}
    for part in (chat_mc(run), gsm(run, sp), ifeval(run, sp), loops(run, sp)):
        res.update(part)
    write(path, res)
    print("run", run, "done", round(time.time() - t0), "s", {k: round(v["acc"], 4) for k, v in res.items() if "acc" in v}, flush=True)
print("DONE", round(time.time() - t0), "s", flush=True)
