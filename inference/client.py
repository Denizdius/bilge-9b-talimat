"""Chat with the server started by serve.sh. usage: pip install openai; python client.py "Sorun" """
import sys
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
stream = client.chat.completions.create(
    model="talimat", temperature=0.6, top_p=0.9, max_tokens=512, stream=True,
    messages=[{"role": "user", "content": sys.argv[1] if len(sys.argv) > 1 else "Merhaba, kendini tanıtır mısın?"}])
for chunk in stream:
    if chunk.choices: print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
