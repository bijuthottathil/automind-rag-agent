"""Run the golden set, write a report, and exit non-zero if a gate fails.

Usage:
  python evals/run_eval.py --limit 30            # fast PR gate
  python evals/run_eval.py --ragas               # full nightly run with LLM-judged metrics
"""
import argparse
import json
import statistics
import sys
import time
from datetime import date
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from metrics import abstention_correct, hit_at_k, p95, reciprocal_rank  # noqa: E402

from regrag.generation.answer import answer  # noqa: E402
from regrag.retrieval.pipeline import retrieve  # noqa: E402

HERE = Path(__file__).parent


def load_golden(limit: int | None) -> list[dict]:
    items = [json.loads(line) for line in (HERE / "golden.jsonl").read_text().splitlines() if line]
    return items[:limit] if limit else items


def run(limit: int | None, use_ragas: bool) -> dict:
    rows, latencies = [], []
    for item in load_golden(limit):
        t0 = time.perf_counter()
        _, hits = retrieve(item["question"])
        ans = answer(item["question"], hits)
        latencies.append(time.perf_counter() - t0)
        pages = [(h.source, p) for h in hits for p in range(h.page_start, h.page_end + 1)]
        refs = item["expected_refs"]
        in_scope = item["type"] != "out_of_scope"
        # Retrieval: share of expected (source, page) refs found in the top k chunks
        hit5 = (sum(hit_at_k(pages, r["source"], [r["page"]], 5) for r in refs) / len(refs)
                if refs else None)
        rr = max((reciprocal_rank(pages, r["source"], [r["page"]]) for r in refs), default=None)
        # Citations: share of cited chunks that point at an expected ref
        cited_ok = [any(c.source == r["source"] and c.page_start <= r["page"] <= c.page_end
                        for r in refs) for c in ans.citations]
        rows.append({
            "id": item["id"], "type": item["type"], "question": item["question"],
            "answer": ans.text, "contexts": [h.text for h in hits],
            "reference": item["expected_answer"], "in_scope": in_scope,
            "hit_at_5": hit5, "rr_at_10": rr,
            "citation_ok": (sum(cited_ok) / len(cited_ok)) if cited_ok else None,
            "abstain_ok": abstention_correct(ans.text, not in_scope),
        })

    def mean(key):
        vals = [r[key] for r in rows if r[key] is not None]
        return round(statistics.mean(vals), 3) if vals else None

    scores = {
        "hit_rate_at_5": mean("hit_at_5"),
        "mrr_at_10": mean("rr_at_10"),
        "citation_accuracy": mean("citation_ok"),
        "abstention_accuracy": mean("abstain_ok"),
        "p95_latency_s": round(p95(latencies), 2),
    }
    if use_ragas:
        scores |= ragas_scores([r for r in rows if r["in_scope"]])
    return {"date": date.today().isoformat(), "n": len(rows), "scores": scores, "rows": rows}


def ragas_scores(rows: list[dict]) -> dict:
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_recall, faithfulness

    ds = Dataset.from_list([{"question": r["question"], "answer": r["answer"],
                             "contexts": r["contexts"], "ground_truth": r["reference"]}
                            for r in rows])
    # Configure Ragas to use Claude as the judge (JUDGE_MODEL) per the Ragas docs for your version.
    result = evaluate(ds, metrics=[faithfulness, context_recall, answer_relevancy])
    return {k: round(float(v), 3) for k, v in result.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ragas", action="store_true")
    args = ap.parse_args()

    report = run(args.limit, args.ragas)
    out = HERE / "reports" / f"{report['date']}.json"
    out.write_text(json.dumps(report, indent=2))
    gates = yaml.safe_load((HERE / "thresholds.yaml").read_text())["gates"]

    failed = []
    print(f"{'metric':<22}{'score':>8}{'gate':>8}")
    for metric, score in report["scores"].items():
        gate = gates.get(metric)
        flag = ""
        if gate is not None and score is not None and score < gate:
            failed.append(metric)
            flag = "  FAIL"
        print(f"{metric:<22}{str(score):>8}{str(gate or '-'):>8}{flag}")
    print(f"report: {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
