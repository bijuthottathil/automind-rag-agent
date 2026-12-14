from automind import access, cache, config
from automind.access import Principal
from automind.agents.llm import add_cache_control
from automind.retrieval.hybrid import Filters


def test_normalize_and_key():
    assert cache.normalize("  What is the RAV4  towing capacity?? ") == \
        "what is the rav4 towing capacity"
    k1 = cache.key("v1|agent|staff", "Towing capacity of the RAV4?")
    assert k1 == cache.key("v1|agent|staff", "towing capacity of the rav4")
    assert k1 != cache.key("v1|agent|customer", "towing capacity of the rav4")


def test_entities_separate_models_stocks_numbers_and_polarity():
    assert cache.entities("Towing capacity of the Toyota RAV4?") != \
        cache.entities("Towing capacity of the Honda CR-V?")
    assert "s:AC-1042" in cache.entities("Is AC-1042 certified?")
    assert "n:1042" not in cache.entities("Is AC-1042 certified?")
    assert "n:30000" in cache.entities("SUVs under $30,000")
    assert cache.entities("SUVs under 30k") == cache.entities("SUVs under $30,000")
    assert not any(e.startswith("n:") for e in cache.entities("Toyota RAV4 vs Mazda CX-5"))
    assert "neg:under" not in str(cache.entities("SUVs under $30,000"))
    assert cache.entities("Is the CR-V reliable?") != cache.entities("Is the CR-V unreliable?")
    assert cache.entities("Which SUVs have AWD?") != cache.entities("Which SUVs don't have AWD?")


def test_roles_limit_document_types(monkeypatch):
    config.get_settings.cache_clear()
    assert access.allowed_doc_types("staff") is None
    assert "pricing_policy" not in access.allowed_doc_types("customer")
    assert access.allowed_doc_types("intruder") == []          # unknown role sees nothing
    with access.acting_as(Principal("u1", "customer")):
        assert "pricing_policy" not in Filters().params()["al"]
        assert not access.can_read_ops()
    assert Filters().params()["al"] is None                    # default role: staff


def test_cost_prices_cached_tokens():
    full = config.cost_usd("claude-sonnet-5-5", 10_000, 0)
    cached = config.cost_usd("claude-sonnet-5-5", 10_000, 0, cache_read=9_000)
    assert round(full, 6) == 0.02 and round(cached, 6) == round(0.002 + 0.0009, 6)
    assert config.cost_usd("gpt-4.1-mini", 1_000_000, 0, cache_read=1_000_000) == 0.10


def test_prompt_cache_marks_system_and_tool_loops_only():
    one = add_cache_control({"system": "rules", "messages": [{"role": "user",
                                                              "content": "hi"}]})
    assert one["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in one                          # unique tail: no auto-cache
    loop = add_cache_control({"system": "rules", "messages": [
        {"role": "user", "content": "hi"},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1",
                                      "content": "x"}]}]})
    assert loop["cache_control"] == {"type": "ephemeral"}


def test_cache_hit_writes_mlflow_trace(tmp_path, monkeypatch):
    """A cache hit runs no LangChain code, so it gets its own small MLflow trace."""
    import mlflow

    from automind.agentops import exporters

    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    mlflow.set_experiment("cache-trace-test")
    monkeypatch.setattr(exporters, "init_auto_instrumentation", lambda: ["mlflow"])
    exporters.mlflow_cache_trace(
        endpoint="agent", question="my email is [EMAIL], send RAV4 details", user_id="ui",
        run_id="abc123", kind="semantic", similarity=0.97,
        cached_question="my email is [EMAIL] send RAV4 details",
        response={"answer": "I can't send emails, but ...", "citations": ["x"]}, latency_ms=12.3)
    mlflow.flush_trace_async_logging()
    traces = mlflow.search_traces(return_type="list", max_results=1)
    assert traces, "no trace written"
    t = traces[0]
    assert t.info.tags["route"] == "cache" and t.info.tags["cache"] == "semantic"
    assert "[EMAIL]" in str(t.data.spans[0].inputs)
    assert t.info.execution_duration >= 10   # spans the 12.3 ms lookup, not the trace write
