import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import norm_text
import pyarrow.parquet as pq
H = os.path.abspath(os.environ.get("TALIMAT_DATA", "talimat_data")); os.makedirs(H + "/aux", exist_ok=True); os.makedirs(H + "/extra", exist_ok=True)
# 1) cisimcik math_and_logic: fold per-message reasoning into the answer (worked solution), remember keys to replace the answer-only versions
t = pq.read_table(H + "/raw/cisimcik__turkish-chat-max-25k/data/math_and_logic/train.parquet").to_pylist()
keys = []; rows = []; folded = 0
for r in t:
    if r.get("has_tools"): continue
    msgs = []; ok = True
    for m in r["messages"]:
        if m.get("tool_calls") or m["role"] in ("tool", "function"): ok = False; break
        c = m["content"] or ""
        if m["role"] == "assistant" and (m.get("reasoning") or "").strip():
            c = m["reasoning"].strip() + "\n\n" + c.strip(); folded += 1
        msgs.append([m["role"], c])
    if not ok: continue
    u = next((c for ro, c in msgs if ro == "user"), None)
    if u is None: continue
    keys.append(norm_text(u)); rows.append({"src": "chatmath_cisimcik", "tag": "tr", "msgs": msgs})
json.dump(keys, open(H + "/aux/chatmax_math_keys.json", "w"))
with open(H + "/extra/chatmath_cisimcik.jsonl", "w", encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("cisimcik math rows", len(rows), "folded assistant msgs", folded)
# 2) serhatkagans v4: rows with any egitme-flagged turn
v4 = pq.read_table(H + "/raw/serhatkagans__turkish-chat-sft-v4/data/train-00000-of-00001.parquet").to_pylist()
bad = []
for r in v4:
    if any(m.get("egitme") not in (None, "", "null") for m in r["messages"]):
        u = next((m["content"] for m in r["messages"] if m["role"] == "user"), None)
        if u: bad.append(norm_text(u))
json.dump(bad, open(H + "/aux/chatv4_egitme_keys.json", "w")); print("chatv4 egitme rows", len(bad))
