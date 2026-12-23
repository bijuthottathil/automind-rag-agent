"""Show what the reranker does to one question: the search order, then the order after reranking.

Uses the app's own search and reranker on the local database. No LLM, free.

  python scripts/show_rerank.py
  python scripts/show_rerank.py "Is a backup camera failure covered on a Certified car?"
  python scripts/show_rerank.py "Has AC-1058 been in an accident?" --intent vehicle_research
"""
import argparse
import sys
import textwrap
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from automind.retrieval.hybrid import Hit, hybrid_search  # noqa: E402
from automind.retrieval.pipeline import filters_for  # noqa: E402
from automind.retrieval.rerank import rerank  # noqa: E402


def show(title: str, hits: list[Hit], before: dict[int, int] | None = None) -> None:
    print(f"\n{title}")
    for rank, h in enumerate(hits, start=1):
        note = ""
        if before:
            was = before[h.chunk_id]
            note = f"  score {h.score:.3f}  " + ("(same place)" if was == rank else f"(was {was})")
        print(f" {rank}. {h.section_path}{note}")
        print(textwrap.shorten(" ".join(h.text.split()), 110, initial_indent="    ",
                               placeholder=" ..."))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default="Do I need approval before a warranty repair?")
    ap.add_argument("--intent", default="warranty_policy", help="what the router would choose")
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()

    rerank("warm up", hybrid_search("warm up"), 1)     # load the models before timing
    start = time.perf_counter()
    found = hybrid_search(args.question, filters_for(args.question, args.intent))
    searched = time.perf_counter()
    before = {h.chunk_id: i for i, h in enumerate(found, start=1)}
    best = rerank(args.question, list(found), args.top)
    done = time.perf_counter()

    print(f"\nQuestion: {args.question}")
    show(f"1) SEARCH ORDER: {len(found)} passages in {(searched - start) * 1000:.0f} ms",
         found[:args.top])
    show(f"2) AFTER RERANKING: {(done - searched) * 1000:.0f} ms", best, before)


if __name__ == "__main__":
    main()
