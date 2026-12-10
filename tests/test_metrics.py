import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "evals"))
from metrics import abstention_correct, hit_at_k, p95, reciprocal_rank  # noqa: E402


def test_retrieval_metrics():
    pages = [("WHO", 3), ("EU GDP", 41), ("EU GDP", 42)]
    assert hit_at_k(pages, "EU GDP", [42], 5) == 1.0
    assert hit_at_k(pages, "EU GDP", [42], 2) == 0.0
    assert reciprocal_rank(pages, "EU GDP", [41]) == 0.5


def test_abstention_and_p95():
    assert abstention_correct("Not covered by the sources.", True) == 1.0
    assert abstention_correct("Keep at 2-8 C [1].", True) == 0.0
    assert p95([1, 2, 3, 4, 100]) == 100
