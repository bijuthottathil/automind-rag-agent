from regrag.context import edge_order, pack
from regrag.retrieval.hybrid import Hit


def h(i, score, text="x" * 400):
    return Hit(i, "EU GDP", f"s{i}", 1, 1, text, score)


def test_edge_order_puts_best_first_and_second_best_last():
    ordered = edge_order([h(1, 0.9), h(2, 0.8), h(3, 0.1), h(4, 0.5)])
    assert ordered[0].chunk_id == 1 and ordered[-1].chunk_id == 2


def test_pack_respects_budget_and_dedups():
    hits = [h(i, 1 - i / 10) for i in range(10)] + [h(0, 0.95)]
    packed = pack(hits, budget_tokens=400)
    assert len(packed) == 3
    assert len({p.section_path for p in packed}) == len(packed)
