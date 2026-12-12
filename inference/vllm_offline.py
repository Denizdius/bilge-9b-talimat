"""Batch chat with vLLM. usage: python vllm_offline.py [MODEL_ID_OR_PATH]"""
import sys
from vllm import LLM, SamplingParams

llm = LLM(model=sys.argv[1] if len(sys.argv) > 1 else "DenizDius/Bilge-9B-Talimat", dtype="bfloat16", max_model_len=8192)
params = SamplingParams(temperature=0.6, top_p=0.9, repetition_penalty=1.0, max_tokens=512)
questions = ["Fotosentez nedir? Basitçe açıkla.", "Bir araç saatte 80 km hızla 3,5 saat giderse kaç km yol alır? Adım adım çöz."]
for out in llm.chat([[{"role": "user", "content": q}] for q in questions], params):
    print(out.outputs[0].text.strip(), "\n" + "-" * 40)
