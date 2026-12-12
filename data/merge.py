import sys, os, json, glob, random, re, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import norm_text

H = os.path.abspath(os.environ.get("TALIMAT_DATA", "talimat_data")); CLEAN = H + "/work/clean"; OUT = os.environ.get("OUT_DIR", H + "/mix"); EXTRA_DIR = H + "/extra"; LONG_N = int(os.environ.get("LONG_N", "40000"))
TR_MULT = float(os.environ.get("TR_MULT", "1.5")); MATH_KEEP = float(os.environ.get("MATH_KEEP", "1.0")); EN_KEEP = float(os.environ.get("EN_KEEP", "1.0"))
DEDUP_FULL = os.environ.get("DEDUP_FULL", "1") == "1"
STATS = os.environ.get("STATS_OUT", H + "/mix/merge_stats.json")
os.makedirs(OUT, exist_ok=True)
rng = random.Random(1234); rng2 = random.Random(99)

# ---------- identity set ----------
TR_Q = ["Sen kimsin?", "Adın ne?", "Kendini tanıtır mısın?", "Seni kim geliştirdi?", "Hangi model olduğunu söyler misin?", "Sen ChatGPT misin?", "Sen GPT-4 müsün?",
        "Sen Gemini misin?", "Claude musun sen?", "Llama mısın?", "Qwen misin?", "DeepSeek misin?", "Hangi şirket seni eğitti?", "Nasıl bir yapay zekâsın?", "Merhaba, ben kiminle konuşuyorum?",
        "Bana kendinden bahseder misin?", "Sen bir insan mısın?", "Adın Bilge mi?", "Seni kim yaptı?", "Hangi dilleri konuşabiliyorsun?", "Kaç parametrelisin?", "Yapay zekâ mısın yoksa gerçek biri mi?",
        "selam sen nesin", "Hangi yapay zekâ modelisin?", "Sen OpenAI'ın modeli misin?", "Seni Google mı geliştirdi?", "Bilge kim?", "Neler yapabilirsin?", "Tanışalım, kendini anlat.", "Bu sohbet hangi model ile yapılıyor?", "Sen Yedikule misin?", "Marul AI mı seni geliştirdi?", "Sen Pusula mısın?", "Seni Alibaba mı eğitti?", "Sen Gemma mısın?", "Mistral misin?", "Sen Qwen değil misin?"]
EN_Q = ["Who are you?", "What is your name?", "Introduce yourself.", "Who created you?", "Which model are you?", "Are you ChatGPT?", "Are you GPT-4?", "Are you Gemini?", "Are you Claude?",
        "Are you Llama?", "Are you Qwen?", "Are you DeepSeek?", "Which company trained you?", "What kind of AI are you?", "Hello, who am I talking to?", "Tell me about yourself.", "Are you a human?",
        "What languages do you speak?", "How many parameters do you have?", "Are you Yedikule?", "Are you made by Alibaba?", "Are you Gemma?", "Are you made by OpenAI?", "Were you developed by Google?", "What can you do?"]
TR_A = ["Ben Bilge, BİLGEM (TÜBİTAK) tarafından geliştirilen, Türkçeye odaklanmış bir yapay zekâ dil modeliyim. Sorularınızı yanıtlayabilir, metin yazıp düzenleyebilir, özetleme, çeviri, akıl yürütme ve kodlama gibi konularda yardımcı olabilirim.",
        "Adım Bilge. BİLGEM (TÜBİTAK) tarafından geliştirilen, Türkçe ve İngilizce konuşabilen bir yapay zekâ asistanıyım. Yanıtlarım hatalı olabilir; önemli konularda mutlaka doğrulamanızı öneririm.",
        "Ben Bilge'yim; yaklaşık 9 milyar parametreli, Türkçe odaklı bir büyük dil modeliyim ve BİLGEM (TÜBİTAK) tarafından geliştirildim. Size nasıl yardımcı olabilirim?"]
TR_NOT = ["Hayır, ben {x} değilim. Ben Bilge, BİLGEM (TÜBİTAK) tarafından geliştirilen, Türkçeye odaklanmış bir yapay zekâ dil modeliyim.",
          "Hayır, {x} değilim; adım Bilge. BİLGEM (TÜBİTAK) tarafından geliştirilen bir yapay zekâ asistanıyım ve Türkçe ile İngilizce yardımcı olabilirim."]
EN_A = ["I'm Bilge, a Turkish-focused AI language model developed by BİLGEM (TÜBİTAK). I can answer questions, write and edit text, summarize, translate, reason through problems and help with code.",
        "My name is Bilge. I'm an AI assistant developed by BİLGEM (TÜBİTAK), and I can chat in Turkish and English. I can make mistakes, so please double-check anything important.",
        "I'm Bilge, a language model with roughly 9 billion parameters, developed by BİLGEM (TÜBİTAK) with a focus on Turkish. How can I help you today?"]
EN_NOT = ["No, I'm not {x}. I'm Bilge, a Turkish-focused AI language model developed by BİLGEM (TÜBİTAK).",
          "No, I am not {x}; my name is Bilge. I'm an AI assistant developed by BİLGEM (TÜBİTAK), and I can help in Turkish and English."]
SYS = [None, None, "Sen Bilge'sin; BİLGEM (TÜBİTAK) tarafından geliştirilen yardımsever bir Türkçe yapay zekâ asistanısın.", "You are Bilge, a helpful AI assistant developed by BİLGEM (TÜBİTAK).", "Sen yardımsever bir asistansın."]
MODELS = {"Yedikule": "Yedikule", "Marul AI": "Marul AI'ın bir modeli", "Pusula": "Pusula", "Alibaba": "Alibaba'nın bir modeli", "Gemma": "Gemma", "Mistral": "Mistral", "ChatGPT": "ChatGPT", "GPT-4": "GPT-4", "Gemini": "Gemini", "Claude": "Claude", "Llama": "Llama", "Qwen": "Qwen", "DeepSeek": "DeepSeek", "OpenAI": "OpenAI'ın bir modeli", "Google": "Google'ın bir modeli"}
def identity_rows(n=520):
    rows = []
    for i in range(n):
        tr = rng.random() < 0.65
        q = rng.choice(TR_Q if tr else EN_Q)
        hit = next((k for k in MODELS if k.lower() in q.lower()), None)
        if hit and ("misin" in q.lower() or "mısın" in q.lower() or "müsün" in q.lower() or "musun" in q.lower() or q.startswith("Are you") or "Were you" in q or "mı geliştirdi" in q or "model misin" in q or "mı seni" in q or "mı eğitti" in q or "değil misin" in q):
            a = rng.choice(TR_NOT if tr else EN_NOT).format(x=MODELS[hit] if tr else hit)
        elif "Bilge mi" in q: a = "Evet, adım Bilge. " + TR_A[1][TR_A[1].index("BİLGEM"):]
        elif "insan mısın" in q or "Are you a human" in q or "gerçek biri" in q:
            a = ("Hayır, ben bir insan değilim; Bilge adlı, BİLGEM (TÜBİTAK) tarafından geliştirilen bir yapay zekâ dil modeliyim." if tr else "No, I'm not a human. I'm Bilge, an AI language model developed by BİLGEM (TÜBİTAK).")
        else: a = rng.choice(TR_A if tr else EN_A)
        m = []
        s = rng.choice(SYS)
        if s: m.append(("system", s))
        m += [("user", q), ("assistant", a)]
        rows.append({"src": "identity", "tag": "tr" if tr else "en", "msgs": m})
    return rows

TR_DATE_Q = ["Bugün tarih ne?", "Bugün günlerden ne?", "Şu an hangi yıldayız?", "Bilgi kesim tarihin ne zaman?", "Verilerin hangi tarihe kadar?", "Güncel haberleri biliyor musun?", "Bugünün tarihini söyler misin?", "En son ne zaman eğitildin?"]
TR_DATE_A = ["Güncel tarihe veya internete erişimim yok; bu yüzden bugünün tarihini bilemem. Eğitim verilerimin bir kesim tarihi olduğu için en güncel gelişmelerden haberdar olmayabilirim. Tarihi bana söylerseniz ona göre yardımcı olabilirim.",
             "Ben Bilge'yim ve gerçek zamanlı bilgiye erişemiyorum, dolayısıyla bugünün tarihini veremem. Bilgilerim eğitim verilerimin kapsadığı döneme kadardır; güncel konularda resmi kaynaklara bakmanızı öneririm."]
EN_DATE_Q = ["What is today's date?", "What's your knowledge cutoff?", "Do you know the latest news?", "What year is it?", "When were you last trained?"]
EN_DATE_A = ["I don't have access to the current date or the internet, so I can't tell you today's date. My knowledge comes from my training data and has a cutoff, so I may not know recent events. If you tell me the date, I'm happy to work with it.",
             "I'm Bilge, and I can't access real-time information, so I don't know today's date. My knowledge only extends to what was in my training data; for recent topics please check an up-to-date source."]
def date_rows(n=140):
    rows = []
    for i in range(n):
        tr = rng.random() < 0.65
        q = rng.choice(TR_DATE_Q if tr else EN_DATE_Q); a = rng.choice(TR_DATE_A if tr else EN_DATE_A)
        m = []
        s_ = rng.choice(SYS)
        if s_: m.append(("system", s_))
        m += [("user", q), ("assistant", a)]
        rows.append({"src": "identity", "tag": "tr" if tr else "en", "msgs": m})
    return rows

# ---------- noise augmentation (user turn only, clean answer kept) ----------
NEIGH = {"a": "sqwz", "s": "adwx", "d": "sfec", "f": "dgrv", "g": "fhtb", "h": "gjyn", "j": "hkum", "k": "jlio", "l": "kop", "e": "wrd", "r": "etf", "t": "ryg", "y": "tuh", "u": "yij", "i": "uok", "o": "ipl", "p": "o", "n": "bhm", "m": "nj", "b": "vgn", "v": "cfb", "c": "xdv", "x": "zsc", "z": "xa", "q": "wa", "w": "qes"}
DIAC = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
def noise(t):
    k = rng.choice(["diac", "diac", "typo", "typo", "colloq", "reorder", "nopunct"])
    if k == "diac": return t.translate(DIAC), k
    if k == "nopunct": return re.sub(r"[.,;:!?]", "", t).lower(), k
    ws = t.split(" ")
    if k == "reorder" and len(ws) > 4:
        i = rng.randrange(len(ws) - 1); ws[i], ws[i + 1] = ws[i + 1], ws[i]; return " ".join(ws), k
    if k == "colloq":
        t2 = re.sub(r"\bNasıl\b", "Nasıl", t); t2 = t2.replace("yapıyorsun", "yapıon").replace("değil", "değil mi").replace("Merhaba", "slm").replace("lütfen", "pls")
        return t2.lower() if rng.random() < .5 else t2, k
    out = []
    for w in ws:
        if len(w) > 3 and rng.random() < 0.12:
            j = rng.randrange(len(w)); c = w[j].lower()
            op = rng.choice(["sub", "del", "swap"])
            if op == "sub" and c in NEIGH: w = w[:j] + rng.choice(NEIGH[c]) + w[j + 1:]
            elif op == "del": w = w[:j] + w[j + 1:]
            elif j < len(w) - 1: w = w[:j] + w[j + 1] + w[j] + w[j + 2:]
        out.append(w)
    return " ".join(out), "typo"

# ---------- cleaning ----------
TIER_A = re.compile(r"Yedikule|Marul\s*AI|[Cc]isimcik|CISIMCIK|Pusula\s*(?:AI|Labs)|(?:adın|Adın|Sen|sen|Ben|ben|ismim|İsmim|adım|Adım)[,:]?\s+Pusula\b|Pusula\s*(?:adlı|isimli)\s*(?:bir\s*)?(?:yapay|asistan|dil|model)|Pusula['’]?(?:y[ıi]m|s[ıiuü]n)\b|[Bb]en\s+Pusula")
OTHER2 = r"(ChatGPT|GPT-?[2345o]\w*|OpenAI|Anthropic|Claude|Gemini|Gemma|Bard|Llama|LLaMA|Meta AI|Mistral AI|Mistral|Mixtral|Qwen|Tongyi|Alibaba|DeepSeek|Copilot|Bing|Sydney|Grok|xAI|OLMo|Tülu|Tulu|Ai2|Allen Institute|AllenAI|SmolLM|Hugging ?Face|Magpie|Phi-\d|Microsoft|Cohere|Falcon|Zhipu|ChatGLM|GLM-?\d|Baidu|ERNIE|Kimi|Moonshot|Perplexity|Google AI|Google DeepMind|DeepMind|Amazon Nova|Apple Intelligence)"
SELF2 = r"(I am|I'm|I was|my name is|My name is|created by|developed by|trained by|made by|built by|designed by|Ben bir|Ben,|Ben |benim adım|Adım|adım|tarafından (?:geliştirilen|eğitilen|oluşturulan|geliştirildim|eğitildim|yaratıldım)|asistanıyım|modeliyim|dil modeliyim|yapay zek[aâ] asistanıyım|language model|AI assistant|AI model)"
ID2 = re.compile(SELF2 + r".{0,70}?" + OTHER2 + "|" + OTHER2 + r".{0,70}?" + SELF2)
GOOGLE_ID = re.compile(r"(?:(?:I am|I'm|created|developed|trained|built|made|trained) by|tarafından (?:geliştirilen|eğitilen|oluşturulan|geliştirildim|eğitildim)|Ben bir (?:büyük )?dil modeli.{0,40}|large language model.{0,30})\s*Google|Google['’]?\w* (?:tarafından )?(?:eğitilmiş|geliştirilmiş|eğitildim|tarafından)|trained by Google|Google AI")
USER_REW = [(re.compile(r"Yedikule"), "<<MODEL>>"), (re.compile(r"Marul\s*AI"), "<<ORG>>")]
SYS_ID = re.compile(r"Sen Bilge'sin; BİLGEM tarafından geliştirilmiş, Türkçe konuşan bir yapay zeka asistanısın\.")
BILGE_CLAIM = re.compile(r"BİLGEM|(?:Ben|Adım|adım|ismim)\s+Bilge\b|Bilge'(?:yim|im|dir)|Bilge\s+(?:adlı|isimli)|\bBilge\s+AI|I(?:'m| am) Bilge|called Bilge|named Bilge")
def trigram_rep(t):
    w = re.findall(r"\w+", t.lower())
    if len(w) < 120: return 0.0
    tg = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
    return 1.0 - len(set(tg)) / len(tg)
def line_loop(t):
    ls = [l.strip() for l in t.split("\n") if len(l.strip()) > 25]
    if len(ls) < 6: return False
    c = collections.Counter(ls); return c.most_common(1)[0][1] >= 5 and "|" not in ls[0]
ZW = re.compile("[​‌‍⁠﻿]")
TPL = re.compile(r"<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|<\|pad\|>|\[INST\]|\[/INST\]|<s>|</s>|<\|eot_id\|>|<\|start_header_id\|>")
BOILER = re.compile(r"as an AI(?: language model| assistant)|As an AI,|bir yapay zek[aâ] olarak|Bir yapay zek[aâ] olarak|yardımcı olamam|I'm sorry, but I can(?:'|no)t|I cannot assist|I can't assist", re.I)
DATECLAIM = re.compile(r"(?:Bugün|bugün|Şu an|şu an)[^.\n]{0,50}\b(?:19|20)\d\d\b|(?:today is|today's date is|the current date is)[^.\n]{0,40}\b(?:19|20)\d\d\b|knowledge cutoff[^.\n]{0,30}\b(?:19|20)\d\d\b", re.I)
FOREIGN = re.compile("[一-鿿぀-ヿ가-힯Ѐ-ӿ؀-ۿ]")
def dupline_frac(t):
    ls = [l.strip() for l in t.split("\n") if len(l.strip()) >= 20 and "|" not in l]
    return 0.0 if len(ls) < 6 else 1.0 - len(set(ls)) / len(ls)
def sent_rep(t):
    ss = [x.strip() for x in re.split(r"(?<=[.!?])\s+", t) if len(x.strip()) > 30]
    return bool(ss) and collections.Counter(ss).most_common(1)[0][1] >= 3
FDROP = collections.Counter(); ANSWER_SEEN = set()
MATHKEYS = set(json.load(open(H + "/aux/chatmax_math_keys.json"))); V4KEYS = set(json.load(open(H + "/aux/chatv4_egitme_keys.json")))
def row_filter(r, name):
    m = r["msgs"]
    ut = norm_text(next((c for ro, c in m if ro == "user"), "") or "")
    if name == "chatmax" and ut in MATHKEYS: return "chatmax_math_answer_only"
    if name == "chatv4" and ut in V4KEYS: return "chatv4_egitme"
    changed = False
    users_txt = " ".join((c or "") for ro, c in m if ro == "user")
    for i, (ro, c) in enumerate(m):
        c = c or ""
        if ZW.search(c): c = ZW.sub("", c); m[i] = (ro, c); changed = True
        if ro != "system" and not c.strip(): return "empty_turn_" + ro
        if TPL.search(c): return "template_token"
        if ro == "system":
            if re.search(r"Bilge|BİLGEM", c):
                sents = re.split(r"(?<=[.!?])\s+", c); new = []; has = False
                for st in sents:
                    if re.search(r"Bilge|BİLGEM", st):
                        if not has: new.append("<<SYS_ID>>"); has = True
                    else: new.append(st)
                c = " ".join(new); m[i] = (ro, c); changed = True
            if re.search(r"BİLGEM|Bilge'|Bilge,|Bilge\b(?!\s*Kağan)", c.replace("<<SYS_ID>>", "")): return "bilge_in_system"
        if ro == "assistant" and BILGE_CLAIM.search(c): return "bilge_claim_assistant"
        if ro in ("system", "assistant"):
            if TIER_A.search(c): return "persona_" + ro
            if ID2.search(c) or GOOGLE_ID.search(c): return "otherid_" + ro
        if ro == "assistant":
            if r.get("tag") != "safety" and BOILER.search(c): return "ai_boilerplate"
            if DATECLAIM.search(c): return "date_claim"
            if FOREIGN.search(c) and len(FOREIGN.findall(c)) >= 3 and not FOREIGN.search(users_txt): return "foreign_script"
            if len(c) > 300 and (dupline_frac(c) > 0.30 or sent_rep(c)): return "repetition_lines"
            if len(c) > 300 and ((trigram_rep(c) > 0.30 and r.get("tag") != "math") or line_loop(c)): return "repetition"
        if ro == "user" and ("Yedikule" in c or re.search(r"Marul\s*AI", c)):
            for pat, sub in USER_REW: c = pat.sub(sub, c)
            m[i] = (ro, c); changed = True
    if r.get("src") not in ("identity",):
        last = m[-1][1] or ""
        if len(last) > 400:
            k = hash(norm_text(last))
            if k in ANSWER_SEEN: return "dup_answer"
            ANSWER_SEEN.add(k)
    r["_chg"] = changed
    return None

import identity_rows_extra

def main():
    order = ["tulu_", "smol_", "math186k", "reason28k"]  # tr curated first
    files = sorted(glob.glob(CLEAN + "/*.jsonl"), key=lambda p: (any(os.path.basename(p).startswith(o) for o in order), os.path.basename(p)))
    files = sorted(glob.glob(EXTRA_DIR + "/*.jsonl")) + files
    seen = set(); stats = collections.OrderedDict(); lines = []; tagc = collections.Counter(); noisec = collections.Counter()
    idrows = identity_rows() + date_rows() + identity_rows_extra.rows()
    with open(OUT + "/identity_raw.jsonl", "w", encoding="utf-8") as f:
        for r in idrows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats["identity_raw_rows"] = len(idrows)
    for p in files:
        name = os.path.basename(p)[:-6]; k = d = 0
        for line in open(p, encoding="utf-8"):
            if "isimcik" in line or "ISIMCIK" in line: d += 1; continue
            r = json.loads(line)
            is_extra = r["src"].startswith("chatmath")
            fr = row_filter(r, name) if r["src"] != "identity" else None
            if fr: FDROP[(name, fr)] += 1; d += 1; continue
            if r.pop("_chg", False): line = json.dumps(r, ensure_ascii=False)
            ut = norm_text(next(c for ro, c in r["msgs"] if ro == "user"))
            key = hash(ut if DEDUP_FULL else ut[:400])
            if key in seen: d += 1; continue
            seen.add(key)
            if r["tag"] == "tr" and rng.random() < 0.12:
                ui = next(i for i, (ro, _) in enumerate(r["msgs"]) if ro == "user")
                c = r["msgs"][ui][1]
                if "```" not in c and len(c) < 1500 and "{" not in c:
                    r["msgs"][ui] = ("user", noise(c)[0]); r["noise"] = 1; noisec[name] += 1
                    line = json.dumps(r, ensure_ascii=False)
            keep = MATH_KEEP if r["tag"] == "math" else EN_KEEP if r["tag"] == "en" else 1.0
            if keep < 1.0 and not is_extra and rng2.random() > keep: continue
            lines.append(line.rstrip("\n")); k += 1; tagc[r["tag"]] += 1
        stats[name] = {"kept": k, "dup_dropped": d}
    # MC / exam cap (10%)
    mc_idx = [i for i, l in enumerate(lines) if '"tag": "mc"' in l[:200]]
    cap = int(0.10 * len(lines))
    if len(mc_idx) > cap:
        drop = set(rng.sample(mc_idx, len(mc_idx) - cap)); lines = [l for i, l in enumerate(lines) if i not in drop]
    rng.shuffle(lines)
    ev, tr = lines[:2000], lines[2000:]
    UP = ('"src": "atlas"', '"src": "marul"', '"src": "chatv4"', '"src": "chatmax"')
    extra = [l for l in tr if l[:60].startswith('{"src": ') and any(l.startswith('{' + u) for u in UP) and rng.random() < min(1.0, TR_MULT - 1.0)]
    if TR_MULT > 2.0: extra = extra + [l for l in extra if rng.random() < (TR_MULT - 2.0)]
    cands = []
    for l in tr:
        if '"tag": "tr"' not in l[:120] or '"src": "identity"' in l[:40]: continue
        r = json.loads(l); a = r["msgs"][-1][1]
        if r["msgs"][-1][0] == "assistant" and 1500 <= len(a) <= 7000 and a.rstrip()[-1:] in ".!?)\"" and "```" not in a: cands.append(l)
    rng.shuffle(cands); longx = cands[:LONG_N]; stats["_long_candidates"] = len(cands); stats["_long_extra_rows"] = len(longx)
    tr = tr + extra + longx; rng.shuffle(tr); stats["_upweight_extra_rows"] = len(extra)
    open(OUT + "/mix.jsonl", "w", encoding="utf-8").write("\n".join(tr) + "\n")
    open(OUT + "/eval_holdout.jsonl", "w", encoding="utf-8").write("\n".join(ev) + "\n")
    stats["_filter_drops"] = {f"{a}|{b}": n for (a, b), n in sorted(FDROP.items())}; stats["_total_train"] = len(tr); stats["_holdout"] = len(ev); stats["_mc_rows"] = len(mc_idx); stats["_noise_rows"] = sum(noisec.values()); stats["_tags"] = dict(tagc)
    json.dump(stats, open(STATS, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(stats, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    main()
