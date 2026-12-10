import pytest

from automind.agentops import current_run, record_llm, span, start_run, traced
from automind.config import get_settings


@pytest.fixture(autouse=True)
def no_store(monkeypatch):
    monkeypatch.setenv("STORE_TRACES", "false")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_run_collects_nested_spans_tokens_and_cost():
    with start_run("test", "q?") as run:
        with span("router", kind="node"):
            record_llm("claude-haiku-5-5", 1000, 100)
        with span("rag", kind="node"):
            with span("hybrid_search", kind="retrieval"):
                pass
            record_llm("claude-sonnet-5-5", 2000, 500)
    names = {s.name: s for s in run.spans}
    assert names["hybrid_search"].parent_id == names["rag"].span_id
    assert run.llm_calls == 2 and run.input_tokens == 3000 and run.output_tokens == 600
    assert run.cost_usd == pytest.approx((1000 * 0.1 + 100 * 0.5 + 2000 * 2 + 500 * 10) / 1e6)
    assert run.retrieval_ms == names["hybrid_search"].latency_ms
    assert run.latency_ms >= max(s.latency_ms for s in run.spans)
    assert current_run() is None


def test_errors_are_recorded_and_reraised():
    @traced("explode", kind="tool")
    def explode():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError), start_run("test", "q?") as run:
        explode()
    assert run.status == "error" and "boom" in run.error
    assert run.spans[0].status == "error" and run.tool_calls == 1


def test_span_without_run_is_safe():
    with span("orphan"):
        record_llm("claude-haiku-5-5", 10, 10)
