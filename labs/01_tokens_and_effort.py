"""Lab 1, LLM fundamentals: tokens, context windows, cost and effort.

    ant auth login        # or export ANTHROPIC_API_KEY
    python labs/01_tokens_and_effort.py

1. The chars/4 rule of thumb vs. the real token count (count_tokens is free).
2. What one AutoMind request costs at each model's price.
3. Current Claude models take no temperature: depth and spend are steered with `effort`.
   The same question is asked at low / medium / high effort and the usage is compared.
"""
from pathlib import Path

import anthropic

from automind.config import MODEL_PRICES, cost_usd

ROOT = Path(__file__).resolve().parents[1]
client = anthropic.Anthropic()
MODEL = "claude-sonnet-5-5"

policy = (ROOT / "data/corpus/policies/warranty_policy.md").read_text()
question = "Is a transmission failure at 80,000 miles covered on a Certified vehicle?"
messages = [{"role": "user", "content": f"<policy>\n{policy}\n</policy>\n\n{question}"}]

# 1. Tokens: estimate vs. reality
real = client.messages.count_tokens(model=MODEL, messages=messages).input_tokens
est = len(messages[0]["content"]) // 4
err = 100 * (est - real) / real
print(f"chars/4 estimate: {est:,}   count_tokens: {real:,}   error: {err:+.1f}%")

# 2. Price of that prompt (plus a 400-token answer) on each model
for model in MODEL_PRICES:
    print(f"  {model:22s} ${cost_usd(model, real, 400):.5f} per request")

# 3. Effort instead of temperature
for effort in ("low", "medium", "high"):
    msg = client.messages.create(model=MODEL, max_tokens=2048, messages=messages,
                                 output_config={"effort": effort})
    if msg.stop_reason == "refusal":
        print(effort, "refused")
        continue
    text = "".join(b.text for b in msg.content if b.type == "text")
    u = msg.usage
    print(f"\n== effort={effort}: in {u.input_tokens} / out {u.output_tokens} tokens, "
          f"${cost_usd(MODEL, u.input_tokens, u.output_tokens):.5f}\n{text[:400]}")
