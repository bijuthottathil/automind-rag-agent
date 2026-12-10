"""Lab 1, LLM fundamentals, measured on this project's own data.

1. Tokens: count the tokens in a regulation chunk with Anthropic's token counting endpoint
   and compare with the chars/4 estimate used by context.py.
2. Context window: how many chunks fit the 6,000-token evidence budget, and what it costs.
3. Sampling: answer the same question 5 times at temperature 0.0 and 1.0 and count how many
   distinct answers come back. Grounded RAG answers should use low temperature.

Run: python labs/01_tokens_and_sampling.py "your question"
Write up the numbers in docs/fundamentals.md.
"""
import sys

from anthropic import Anthropic

from regrag.config import get_settings
from regrag.context import estimate_tokens
from regrag.generation.prompts import SYSTEM, format_sources
from regrag.retrieval.pipeline import retrieve


def main(question: str) -> None:
    s = get_settings()
    client = Anthropic(api_key=s.anthropic_api_key)
    _, hits = retrieve(question)
    prompt = f"{format_sources(hits)}\n\nQuestion: {question}"

    exact = client.messages.count_tokens(model=s.generation_model, system=SYSTEM,
                                         messages=[{"role": "user", "content": prompt}])
    print(f"chunks: {len(hits)}  estimated tokens: {estimate_tokens(SYSTEM + prompt)}  "
          f"counted: {exact.input_tokens}")

    for temp in (0.0, 1.0):
        outs = set()
        for _ in range(5):
            msg = client.messages.create(model=s.generation_model, max_tokens=300,
                                         temperature=temp, system=SYSTEM,
                                         messages=[{"role": "user", "content": prompt}])
            outs.add(msg.content[0].text.strip())
        print(f"temperature {temp}: {len(outs)} distinct answers out of 5")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else
         "What records are required after a temperature excursion during transport?")
