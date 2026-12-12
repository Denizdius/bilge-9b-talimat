import re, json, hashlib, random, unicodedata

TR_STOP = set("ve bir bu için ile de da çok olarak gibi daha ne mi ama olan veya her ise ben sen biz siz nasıl neden kadar sonra önce değil var yok bunu şu".split())
EN_STOP = set("the and of to is in that for with as are it this be on or you your what how can an by at from not have".split())
WORD = re.compile(r"[^\W\d_]+", re.U)
TR_CH = set("çğıöşüÇĞİÖŞÜ")

def lang_of(text, limit=1500):
    t = text[:limit].lower()
    ws = WORD.findall(t)
    if len(ws) < 8:
        return "unk"
    tr = sum(w in TR_STOP for w in ws); en = sum(w in EN_STOP for w in ws)
    trc = sum(c in TR_CH for c in text[:limit]) / max(1, len(text[:limit]))
    if tr > en * 1.3 and (tr >= 2 or trc > 0.01): return "tr"
    if en > tr * 1.3 and en >= 2 and trc < 0.003: return "en"
    return "unk"

OTHER = r"(ChatGPT|GPT-?[345]\w*|OpenAI|Anthropic|Claude|Gemini|Bard|Llama|LLaMA|Mistral AI|Mistral|Qwen|Alibaba|DeepSeek|Copilot|Grok|xAI|Yedikule|Marul|OLMo|Tülu|Tulu|SmolLM|Hugging ?Face|Magpie|Phi-\d|Microsoft)"
SELF = r"(I am|I'm|I was|my name is|My name is|created by|developed by|trained by|made by|built by|designed by|Ben bir|Ben,|Ben |benim adım|Adım|tarafından (?:geliştirilen|eğitilen|oluşturulan|geliştirildim|eğitildim|yaratıldım)|asistanıyım|modeliyim)"
ID_RE = re.compile(SELF + r".{0,60}?" + OTHER + "|" + OTHER + r".{0,60}?" + SELF)

def identity_conflict(text):
    return bool(ID_RE.search(text[:6000]))

def fix_system(s):
    s = re.sub(r"Yedikule", "Bilge", s)
    s = re.sub(r"Marul AI", "BİLGEM", s)
    s = re.sub(r"Marul", "Bilge", s)
    return s

CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
def clean_text(t):
    if t is None: return ""
    t = unicodedata.normalize("NFC", str(t))
    t = CTRL.sub("", t).replace("\r\n", "\n")
    return t.strip()

def valid_msgs(msgs, max_chars=60000):
    out = []
    for r, c in msgs:
        c = clean_text(c)
        if r not in ("system", "user", "assistant") or not c:
            return None
        out.append((r, c))
    if not out: return None
    body = out[1:] if out[0][0] == "system" else out
    if len(body) < 2 or len(body) % 2: return None
    for i, (r, _) in enumerate(body):
        if r != ("user" if i % 2 == 0 else "assistant"): return None
    if sum(len(c) for _, c in out) > max_chars: return None
    return out

NORM_RE = re.compile(r"[^\w\s]|_", re.U)
def norm_text(t):
    t = unicodedata.normalize("NFKC", t).lower()
    t = t.replace("ı", "i").replace("İ", "i")
    return " ".join(NORM_RE.sub(" ", t).split())
