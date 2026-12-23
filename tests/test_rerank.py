"""Reranker scores are relevance from 0 to 1, squashed once, so the abstain gate can trigger."""
import pytest

torch = pytest.importorskip("torch")       # in the [ml] extra, not in [dev]

from automind.generation.answer import evidence_is_strong  # noqa: E402
from automind.retrieval import rerank as rr  # noqa: E402
from automind.retrieval.hybrid import Hit  # noqa: E402


class FakeModel:
    """Like CrossEncoder: applies the given activation, or its default (a sigmoid) for None."""
    def __init__(self, logits):
        self.logits = torch.tensor(logits)

    def predict(self, pairs, activation_fn=None):
        return (activation_fn or torch.nn.Sigmoid())(self.logits).numpy()


def hits(n):
    return [Hit(i, "s", "t", "spec", "§", "", "text") for i in range(n)]


def test_one_sigmoid_and_best_first(monkeypatch):
    monkeypatch.setattr(rr, "_model", lambda: FakeModel([-11.0, 4.0]))
    best, worst = rr.rerank("q", hits(2), 2)
    assert (best.chunk_id, worst.chunk_id) == (1, 0)
    assert best.score == pytest.approx(0.982, abs=1e-3) and worst.score < 0.0001


@pytest.mark.parametrize("logit, strong", [(-11.0, False), (-1.1, True)])
def test_gate_stops_unrelated_passages_only(monkeypatch, logit, strong):
    monkeypatch.setattr(rr, "_model", lambda: FakeModel([logit]))
    assert evidence_is_strong(rr.rerank("q", hits(1), 1)) is strong
