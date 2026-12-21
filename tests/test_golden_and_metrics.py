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
    assert len({i["id"] for i in items}) == len({i["question"] for i in items}) == len(items)
    cats = {i["category"] for i in items}
    assert cats == {"vehicle_research", "warranty_policy", "inventory", "comparison", "reviews",
                    "out_of_scope"}
    for i in items:
        assert {"question", "expected_answer", "expected_sources", "expected_contexts",
                "expected_citations", "expected_route"} <= i.keys()


def test_golden_quotes_exist_in_corpus():
    import validate_golden
    assert validate_golden.main() == 0


def golden() -> list[dict]:
    return [json.loads(x) for x in (ROOT / "evals/golden.jsonl").read_text().splitlines()]


def test_golden_set_can_prove_every_gate_even_with_one_miss():
    import yaml
    from scorecard import QUALITY, wilson

    t = yaml.safe_load((ROOT / "evals/thresholds.yaml").read_text())
    items = golden()
    pools = {m: (sum(applies(g) for g in items), t["gates"][m])
             for m, (_, applies) in QUALITY.items()}
    pools["error_rate"] = (len(items), 1 - t["ceilings"]["error_rate"])
    for metric, (n, gate) in pools.items():
        assert wilson((n - 1) / n, n)[0] >= gate, f"{metric}: {n} questions are too few"


def test_added_inventory_questions_are_fair_and_discriminating():
    import csv

    import golden_extra
    from build_golden import matches

    from automind.sql.inventory import InventoryFilter

    vehicles = list(csv.DictReader(open(ROOT / "data/inventory/vehicles.csv")))

    def ids(f):
        return {v["stock_id"] for v in vehicles if matches(v, f)}

    problems = []
    for q, f in golden_extra.INVENTORY:
        parsed = InventoryFilter(**f)   # the app can express it
        hits = ids(f)
        if not 1 <= len(hits) <= parsed.limit:
            problems.append(f"{q}: {len(hits)} matches")
        problems += [f"{q}: {k} changes nothing" for k in f
                     if ids({a: b for a, b in f.items() if a != k}) == hits]
    assert not problems, "\n".join(problems)


def test_broken_set_matches_golden_except_corrupted_items():
    bad = [json.loads(x) for x in (ROOT / "evals/golden_broken.jsonl").read_text().splitlines()]
    assert [b["id"] for b in bad] == [g["id"] for g in golden()]
    changed = [b for b, g in zip(bad, golden(), strict=True) if b != g]
    assert len(changed) == 13 and all("corrupted" in b for b in changed)


def test_heldout_set_is_separate_and_grounded():
    """The held-out set quotes real documents, matches real cars, and shares no question with
    the golden set (a question in both would be tuned on, so it would not be held out)."""
    import validate_golden

    heldout_path = Path(__file__).parents[1] / "evals" / "heldout.jsonl"
    held = [json.loads(x) for x in heldout_path.read_text().splitlines() if x]
    assert validate_golden.main([str(heldout_path)]) == 0
    assert len(held) >= 50 and all(h["id"].startswith("h") and h["heldout"] for h in held)
    asked = {g["question"].lower() for g in golden()}
    assert not [h["id"] for h in held if h["question"].lower() in asked]
    assert all(h["expected_stock_ids"] for h in held if h["category"] == "inventory")
