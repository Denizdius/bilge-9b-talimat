import sys, os, json, glob, random, re
from multiprocessing import Pool
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

H = os.path.abspath(os.environ.get("TALIMAT_DATA", "talimat_data")); RAW = H + "/raw"; OUT = H + "/work/norm"
os.makedirs(OUT, exist_ok=True)

def msgs_from(lst):
    out = []
    for m in lst:
        role = m.get("role"); content = m.get("content")
        tc = m.get("tool_calls")
        if role in ("tool", "function") or (tc is not None and str(tc) not in ("None", "nan", "[]")):
            return None
        out.append((role, content))
    return out

def rows_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip(): yield json.loads(line)

def load(name):
    if name == "atlas":
        for r in rows_jsonl(RAW + "/AlicanKiraz0__Turkce-Atlas-Instruct/train.chat.jsonl"):
            yield "tr", msgs_from(r["messages"])
    elif name == "marul":
        for r in rows_jsonl(RAW + "/MarulAI__Marul-SFT-TR/marul_sft_tr.jsonl"):
            yield "tr", msgs_from(r["messages"])
    elif name == "chatv4":
        d = pd.read_parquet(glob.glob(RAW + "/serhatkagans__turkish-chat-sft-v4/data/*.parquet")[0])
        for ms, tools in zip(d.messages, d.tools):
            if tools is not None and str(tools) not in ("None", "nan", "[]"): continue
            yield "tr", msgs_from([dict(m) for m in ms])
    elif name == "chatmax":
        for p in sorted(glob.glob(RAW + "/cisimcik__turkish-chat-max-25k/data/*/train.parquet")):
            d = pd.read_parquet(p)
            for ms, ht in zip(d.messages, d.has_tools):
                if ht: continue
                yield ("mc" if "multiple_choice" in p else "tr"), msgs_from([dict(m) for m in ms])
    elif name == "sftv1":
        for r in rows_jsonl(glob.glob(RAW + "/AlicanKiraz0__Turkish-SFT-Dataset-v1.0/*.jsonl")[0]):
            m = [("system", r.get("system"))] if r.get("system") else []
            yield "tr", m + [("user", r["user"]), ("assistant", r["assistant"])]
    elif name == "cot":
        for r in rows_jsonl(RAW + "/AlicanKiraz0__Turkish-CoT-Instruct-Dataset/train.jsonl"):
            yield "tr", msgs_from(r["messages"])
    elif name == "math186k":
        d = pd.read_parquet(RAW + "/ituperceptron__turkish-math-186k/parquet_001.parquet")
        d = d[(d.problem_is_valid == "Evet") & (d.solution_is_valid == "Evet")]
        for p, s in zip(d.problem, d.solution):
            yield "math", [("user", p), ("assistant", s)]
    elif name == "reason28k":
        d = pd.read_parquet(RAW + "/ituperceptron__turkish-general-reasoning-28k/parquet_001.parquet")
        for p, s in zip(d.prompt, d.response):
            yield "tr", [("user", p), ("assistant", s)]
    elif name == "exam_bezir":
        d = pd.read_parquet(glob.glob(RAW + "/bezir__turkish_exam_instructions/data/*.parquet")[0])
        for q, a in zip(d.soru, d.cevap):
            yield "mc", [("user", q), ("assistant", a)]
    elif name == "exam_yeniguno":
        d = pd.read_parquet(glob.glob(RAW + "/yeniguno__turkish-university-entrance-exam-questions/data/*.parquet")[0], columns=["course","question_text","answers","has_image","has_dependency","answer"])
        for c, q, ans, img, dep, a in zip(d.course, d.question_text, d.answers, d.has_image, d.has_dependency, d.answer):
            if img or dep or not a or not len(ans): continue
            opts = {x["code"]: x["text"] for x in ans}
            if str(a).strip() not in opts: continue
            a = str(a).strip()
            prompt = q.strip() + "\n\n" + "\n".join(f"{k}) {v}" for k, v in opts.items())
            yield "mc", [("user", prompt), ("assistant", f"Doğru cevap: **{a}) {opts[a]}**")]
    elif name == "tquad2":
        j = json.load(open(glob.glob(RAW + "/husnu__tquad2/*train*.json")[0]))
        for art in j["data"]:
            for par in art["paragraphs"]:
                ctx = par["context"]
                for qa in par["qas"]:
                    if qa.get("is_impossible") or not qa.get("answers"):
                        a = "Verilen metinde bu sorunun cevabı yer almıyor."
                    else:
                        a = qa["answers"][0]["text"]
                    yield "mc", [("user", "Aşağıdaki metni oku ve soruyu yalnızca metindeki bilgiye dayanarak yanıtla. Cevap metinde yoksa bunu belirt.\n\nMetin:\n" + ctx + "\n\nSoru: " + qa["question"]), ("assistant", a)]

TULU = {
    "ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980": ("en", None),
    "ai2-adapt-dev/personahub_math_v5_regen_149960": ("math", 100000),
    "allenai/tulu-3-sft-personas-math-grade": ("math", None),
    "ai2-adapt-dev/tulu_v3.9_personahub_math_interm_algebra_20k": ("math", None),
    "ai2-adapt-dev/numinamath_tir_math_decontaminated": ("math", 64312),
    "ai2-adapt-dev/personahub_code_v2_34999": ("en", None),
    "ai2-adapt-dev/evol_codealpaca_heval_decontaminated": ("en", 60000),
    "ai2-adapt-dev/tulu_v3.9_wildchat_100k": ("en", 80000),
    "ai2-adapt-dev/flan_v2_converted": ("en", 40000),
    "ai2-adapt-dev/no_robots_converted": ("en", None),
    "ai2-adapt-dev/oasst1_converted": ("en", None),
    "ai2-adapt-dev/coconot_converted": ("safety", None),
    "ai2-adapt-dev/tulu_v3.9_synthetic_finalresp_wildguardmixtrain_decontaminated_50k": ("safety", 30000),
    "ai2-adapt-dev/tulu_v3.9_wildjailbreak_decontaminated_50k": ("safety", 30000),
    "ai2-adapt-dev/tulu_v3.9_sciriff_10k": ("en", None),
    "ai2-adapt-dev/tulu_v3.9_table_gpt_5k": ("en", None),
}
SMOL = {"smoltalk_smollm3_smol_magpie_ultra_no_think": 150000, "smoltalk_smollm3_systemchats_30k_no_think": 30000,
        "smoltalk_smollm3_smol_summarize_no_think": 15000, "smoltalk_smollm3_smol_rewrite_no_think": 15000, "OpenHermes_2.5_no_think": 80000}
CAPS = {"math186k": 100000, "exam_bezir": 35000, "tquad2": 25000}

def check_lang(tag, msgs):
    u = next((c for r, c in msgs if r == "user"), ""); a = next((c for r, c in msgs if r == "assistant"), "")
    if len(u) < 80 or len(a) < 200: return True
    if re.search(r"çevir|tercüme|translat|dilinde|language|İngilizce|Türkçe'ye|to english|to turkish", u, re.I): return True
    if a.count("```") >= 2 or "def " in a[:400]: return True
    lu, la = lang_of(u), lang_of(re.sub(r"<think>.*?</think>", "", a, flags=re.S))
    return not ((lu == "tr" and la == "en") or (lu == "en" and la == "tr"))

def write(name, rows):
    st = dict(read=0, invalid=0, identity=0, lang=0, kept=0)
    with open(f"{OUT}/{name}.jsonl", "w", encoding="utf-8") as f:
        for tag, msgs in rows:
            st["read"] += 1
            m = valid_msgs(msgs) if msgs else None
            if m is None: st["invalid"] += 1; continue
            m = [(r, fix_system(c) if r == "system" else c) for r, c in m]
            if any(identity_conflict(c) for r, c in m if r in ("assistant", "system")): st["identity"] += 1; continue
            if not check_lang(tag, m): st["lang"] += 1; continue
            st["kept"] += 1
            f.write(json.dumps({"src": name, "tag": tag, "msgs": m}, ensure_ascii=False) + "\n")
    return st

def run_tulu(_):
    rng = random.Random(1)
    d = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(RAW + "/allenai__tulu-3-sft-mixture/data/*.parquet"))])
    stats = {}
    for src, (tag, cap) in TULU.items():
        sub = d[d.source == src]; idx = list(range(len(sub)))
        if cap and len(idx) > cap: idx = rng.sample(idx, cap)
        rows = [(tag, msgs_from([dict(m) for m in sub.messages.iloc[i]])) for i in idx]
        stats["tulu:" + src.split("/")[-1]] = write("tulu_" + src.split("/")[-1], rows)
    return stats

def run_smol(name):
    rng = random.Random(2)
    d = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(RAW + f"/HuggingFaceTB__smoltalk2/SFT/{name}-*.parquet"))])
    cap = SMOL[name]; idx = list(range(len(d)))
    if cap and len(idx) > cap: idx = rng.sample(idx, cap)
    rows = [("en", msgs_from([dict(m) for m in d.messages.iloc[i]])) for i in idx]
    return {"smol:" + name: write("smol_" + name, rows)}

def run_simple(name):
    rng = random.Random(3)
    rows = list(load(name)); cap = CAPS.get(name)
    if cap and len(rows) > cap: rows = rng.sample(rows, cap)
    return {name: write(name, rows)}

def run(j):
    k, n = j
    return run_tulu(n) if k == "tulu" else run_smol(n) if k == "smol" else run_simple(n)

if __name__ == "__main__":
    simple = sys.argv[1:] or ["atlas", "marul", "chatv4", "chatmax", "sftv1", "cot", "math186k", "reason28k", "tquad2", "exam_bezir", "exam_yeniguno"]
    jobs = [("tulu", 0)] + [("smol", n) for n in SMOL] + [("simple", n) for n in simple]
    only = os.environ.get("ONLY")
    if only: jobs = [j for j in jobs if j[1] in only.split(",") or j[0] in only.split(",")]
    res = {}
    with Pool(12) as p:
        for st in p.imap_unordered(run, jobs):
            res.update(st)
            for k, v in st.items(): print(k, v, flush=True)
    json.dump(res, open(H + "/work/norm_stats%s.json" % ("_" + os.environ["ONLY"][:20] if os.environ.get("ONLY") else ""), "w"), indent=1)
