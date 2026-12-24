"""Show why documents are stored as vectors: the same question searched by keyword and by meaning.

    python scripts/show_vector_search.py
    python scripts/show_vector_search.py "your question"

Free: no LLM. Uses the local database and the embedding model.
"""
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from automind.retrieval.embed import embed_query  # noqa: E402
from automind.retrieval.hybrid import (  # noqa: E402
    Filters,
    fetch_hits,
    keyword_search,
    vector_search,
)

QUESTION = "Can I pull a small boat with a RAV4?"
SHOW = 3


def show(ids: list[int]) -> None:
    if not ids:
        print("   nothing found")
        return
    by_id = {h.chunk_id: h for h in fetch_hits([(i, 0.0) for i in ids])}
    for n, i in enumerate(ids, 1):
        h = by_id[i]
        text = " ".join(h.text.split())
        print(f" {n}. {h.title}  {h.locator}\n    {text[:100]}{' ...' if len(text) > 100 else ''}")


def main() -> int:
    logging.disable(logging.WARNING)
    question = " ".join(sys.argv[1:]) or QUESTION
    vector = embed_query(question)
    first = ", ".join(f"{x:.3f}" for x in vector[:5])
    print(f"\nQuestion: {question}")
    print(f"As a vector: {len(vector)} numbers [{first}, ...]")
    print("\n1) KEYWORD SEARCH (same words)")
    show(keyword_search(question, SHOW, Filters()))
    print("\n2) VECTOR SEARCH (same meaning)")
    show(vector_search(question, SHOW, Filters()))
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
