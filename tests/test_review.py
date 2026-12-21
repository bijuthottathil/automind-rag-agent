import json
from pathlib import Path

from review import DEBATABLE, apply_reviews, fingerprint, queue

GOLDEN = [json.loads(x) for x in
          (Path(__file__).parents[1] / "evals/golden.jsonl").read_text().splitlines()]


def verdict(g, v):
    return {fingerprint(g): {"verdict": v, "by": "Sam", "note": ""}}


def test_only_an_approval_of_the_current_label_counts():
    g = dict(GOLDEN[0])
    for reviews, expected in [({}, None), (verdict(g, "flagged"), None),
                              (verdict(g, "approved"), "Sam")]:
        apply_reviews([g], reviews)
        assert g["reviewed_by"] == expected
    approved = verdict(g, "approved")
    changed = {**g, "expected_answer": "something else"}
    apply_reviews([changed], approved)
    assert changed["reviewed_by"] is None


def test_debatable_questions_come_first_and_reviewed_ones_leave():
    assert {g["question"] for g in GOLDEN} >= DEBATABLE.keys()
    todo = queue(GOLDEN, {})
    assert {g["question"] for g in todo[: len(DEBATABLE)]} == DEBATABLE.keys()
    assert todo[0] not in queue(GOLDEN, verdict(todo[0], "approved"))
