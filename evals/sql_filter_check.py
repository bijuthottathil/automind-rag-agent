"""Quick check of the inventory path alone: the LLM fills the filter for each golden inventory
question, the query runs, and the returned stock numbers are scored (F1) against the labels.
Much faster than the full end-to-end eval when iterating on the filter prompt.

    python evals/sql_filter_check.py                  # uses LLM_PROVIDER (Claude or Ollama)
    python evals/sql_filter_check.py --prompt v1      # compare prompt versions
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
from metrics import sql_f1  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default=None, help="sql_filter prompt version, e.g. v1")
    args = ap.parse_args()

    from automind.agents import graph
    from automind.sql import inventory as inv

    if args.prompt:
        graph.SQL_FILTER_PROMPT = args.prompt
    items = [json.loads(x) for x in (HERE / "golden.jsonl").read_text().splitlines() if x]
    items = [g for g in items if g["category"] == "inventory"]
    scores = []
    for it in items:
        f = graph._inventory_filter(it["question"])
        got = [r["stock_id"] for r in inv.search_inventory(f.model_copy(update={"limit": 50}))]
        s = sql_f1(got, it["expected_stock_ids"])
        scores.append(s)
        mark = "ok " if s == 1 else "BAD"
        print(f"{mark} {s:.2f}  {it['question']}")
        if s < 1:
            print(f"      got {f.model_dump(exclude_none=True, exclude={'sort_by', 'limit'})}\n"
                  f"     want {it['expected_filter']}")
    print(f"\nsql_f1 = {statistics.mean(scores):.3f} on {len(items)} questions "
          f"(prompt {graph.SQL_FILTER_PROMPT})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
