import json
from pathlib import Path

from metrics import (
    citation_accuracy,
    context_precision,
    context_recall,
    facts_found,
    reciprocal_rank,
    sql_f1,
)

ROOT = Path(__file__).parents[1]


def test_metrics():
    assert context_precision(["a", "x", "a"], ["a"]) == (1 + 2 / 3) / 2
    assert context_precision(["x"], ["a"]) == 0.0
    assert context_recall(["Gold plan"], ["the gold  PLAN costs"]) == 1.0
    assert reciprocal_rank(["needle"], ["hay", "a needle"]) == 0.5
    assert citation_accuracy(["[A § 1]", "[B § 2]"], ["[A § 1]"]) == 0.5
    assert sql_f1(["a", "b"], ["a"]) == 2 * 0.5 * 1 / 1.5 and sql_f1([], []) == 1.0
    assert facts_found("Payment is $437.40 at 7.99%", {"p": 437.4, "apr": 7.99}) == 1.0


def test_golden_set_shape():
    items = [json.loads(x) for x in (ROOT / "evals/golden.jsonl").read_text().splitlines()]
    assert 100 <= len(items) <= 150
    cats = {i["category"] for i in items}
    assert cats == {"vehicle_research", "warranty_policy", "inventory", "comparison", "reviews",
                    "out_of_scope"}
    for i in items:
        assert {"question", "expected_answer", "expected_sources", "expected_contexts",
                "expected_citations", "expected_route"} <= i.keys()


def test_golden_quotes_exist_in_corpus():
    import validate_golden
    assert validate_golden.main() == 0
