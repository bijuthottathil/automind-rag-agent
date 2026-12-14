from automind.aliases import models_in, stocks_in
from automind.context import edge_order, pack
from automind.retrieval.fusion import rrf
from automind.retrieval.hybrid import Hit, cite_tag
from automind.retrieval.pipeline import filters_for


def h(i, score, text="x" * 400, locator="§ 1. A"):
    return Hit(i, "warranty_policy", "Warranty", "warranty", f"s{i}", locator, text, score)


def test_rrf_rewards_items_in_both_lists():
    ids = [i for i, _ in rrf([[1, 2, 3], [3, 4, 1]], k=60)]
    assert ids[0] in {1, 3} and set(ids) == {1, 2, 3, 4}
    assert rrf([[], []]) == []


def test_edge_order_and_pack():
    ordered = edge_order([h(1, 0.9), h(2, 0.8), h(3, 0.1), h(4, 0.5)])
    assert ordered[0].chunk_id == 1 and ordered[-1].chunk_id == 2
    packed = pack([h(i, 1 - i / 10) for i in range(10)] + [h(0, 0.95)], budget_tokens=400)
    assert len(packed) == 3 and len({p.section_path for p in packed}) == 3


def test_cite_tags():
    assert cite_tag(h(1, 1)) == "[Warranty § 1. A]"
    assert cite_tag(h(1, 1, locator="p. 41")) == "[Warranty, p. 41]"


def test_aliases_and_filters():
    assert models_in("Compare the Honda CR-V and Toyota RAV4") == ["toyota_rav4", "honda_crv"]
    assert models_in("civic vs cx-5") == ["honda_civic", "mazda_cx5"]
    assert stocks_in("what about ac-1042?") == ["AC-1042"]
    f = filters_for("How often should the Outback get an oil change?", "vehicle_research")
    assert f.model_keys == ["subaru_outback"] and "manual" in f.doc_types
    f = filters_for("Inspection of AC-1015?", "vehicle_research")
    assert f.stock_ids == ["AC-1015"] and f.doc_types == ["inspection", "vehicle_history"]
    assert filters_for("Compare RAV4 and CR-V", "comparison").model_keys is None


def test_interleave_balances_models():
    from automind.retrieval.pipeline import _interleave
    a = [h(1, 0.9), h(2, 0.8), h(3, 0.7)]
    b = [h(4, 0.2), h(5, 0.1)]
    assert [x.chunk_id for x in _interleave([a, b], 4)] == [1, 4, 2, 5]


def test_expand_to_parents_swaps_text_and_collapses_siblings(monkeypatch):
    from contextlib import contextmanager

    from automind.retrieval import hybrid

    class Conn:
        def execute(self, sql, params):
            class R:
                def fetchall(self):
                    return [(10, "whole report"), (20, "other report")]
            return R()

    @contextmanager
    def fake_connection():
        yield Conn()

    monkeypatch.setattr(hybrid, "connection", fake_connection)
    hits = [Hit(1, "s", "T", "inspection", "R > 2. Brakes", "§ 2. Brakes", "pads", 0.9,
                {"section_id": 10}),
            Hit(2, "s", "T", "inspection", "R > 3. Tires", "§ 3. Tires", "tread", 0.8,
                {"section_id": 10}),
            Hit(3, "f", "F", "spec", "Document", "§ Overview", "fixed chunk", 0.7,
                {"section_id": None}),
            Hit(4, "o", "O", "inspection", "O > 1", "§ 1", "x", 0.6, {"section_id": 20})]
    out = hybrid.expand_to_parents(hits)
    assert [h.chunk_id for h in out] == [1, 3, 4]          # sibling 2 collapsed into 1
    assert out[0].text == "whole report" and out[0].locator == "§ 2. Brakes"
    assert out[0].extra["chunk_text"] == "pads"
    assert out[1].text == "fixed chunk"                     # no parent: unchanged
