"""List the questions that missed a check in an eval report, and say who is more likely wrong:
the app or the golden set.

  python evals/suspects.py                                  # latest report, golden.jsonl
  make suspects GOLDEN=evals/golden_broken.jsonl            # latest report, another golden set
  python evals/suspects.py evals/reports/2026-12-13-e2e-broken.json evals/golden_broken.jsonl

A miss is blamed on the golden item ("GOLDEN?") when the app did its job by every measure that
does not read the golden answer: it was faithful to what it retrieved, and retrieval found the
expected sources. Then a low correctness score means the expected answer disagrees with the
documents, not the app. Otherwise it is marked "APP?".
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
CORRECT_MIN = 0.8      # answer_correctness below this is a miss
SOURCED_MIN = 0.9      # faithfulness / context recall at or above this: the app used the docs


def misses(row: dict) -> list[str]:
    out = []
    if row.get("answer_correctness") is not None and row["answer_correctness"] < CORRECT_MIN:
        out.append(f"correctness {row['answer_correctness']}")
    if row.get("sql_f1") is not None and row["sql_f1"] < 1:
        out.append(f"sql_f1 {row['sql_f1']}")
    if row.get("abstention_ok") == 0:
        out.append("abstention")
    if row.get("route_ok") == 0:
        out.append(f"route {row.get('route')}")
    if row.get("error"):
        out.append("error")
    return out


def blame(row: dict) -> str:
    if row.get("error"):
        return "APP?"
    recall = row.get("context_recall")          # None on SQL answers: nothing to recall
    sourced = ((row.get("faithfulness") or 0) >= SOURCED_MIN
               and (recall is None or recall >= SOURCED_MIN))
    if row.get("answer_correctness") is not None and row["answer_correctness"] < CORRECT_MIN:
        return "GOLDEN?" if sourced else "APP?"
    # SQL, abstention and routing have no judge to cross-check: worth a look either way.
    return "CHECK"


def main() -> int:
    reports = sorted((HERE / "reports").glob("*.json"), key=lambda p: p.stat().st_mtime)
    report = Path(sys.argv[1]) if sys.argv[1:2] not in ([], ["latest"]) else reports[-1]
    golden_path = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "golden.jsonl"
    golden = {g["id"]: g for g in map(json.loads, golden_path.read_text().splitlines()) if g}
    rows = json.loads(report.read_text())["rows"]

    order = {"GOLDEN?": 0, "CHECK": 1, "APP?": 2}
    found = sorted(((r, m) for r in rows if (m := misses(r))), key=lambda x: order[blame(x[0])])
    print(f"{report.name} vs {golden_path.name}: {len(found)} of {len(rows)} questions missed\n")
    for r, m in found:
        g = golden.get(r["id"], {})
        print(f"[{blame(r)}] {r['id']} ({r['category']}): {', '.join(m)}")
        print(f"  question : {r['question']}")
        print(f"  expected : {g.get('expected_answer', '?')}")
        if r.get("sql_f1") is not None and r["sql_f1"] < 1:
            print(f"  exp. ids : {', '.join(g.get('expected_stock_ids', []))}")
        if r.get("abstention_ok") == 0:
            print(f"  should_abstain: {g.get('should_abstain')}")
        if r.get("route_ok") == 0:
            print(f"  route    : expected {g.get('expected_route')}, got {r.get('route')}")
        print(f"  app said : {' '.join(r['answer'].split())[:220]}")
        if r.get("judge_reason"):
            print(f"  judge    : {' '.join(r['judge_reason'].split())[:220]}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
