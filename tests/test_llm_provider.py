import pytest

from automind import config
from automind.agents import llm


@pytest.fixture
def provider(monkeypatch):
    def set_(name: str, **env: str) -> None:
        monkeypatch.setenv("LLM_PROVIDER", name)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        config.get_settings.cache_clear()
        llm.chat.cache_clear()
    yield set_
    config.get_settings.cache_clear()
    llm.chat.cache_clear()


def test_default_provider_is_claude(provider):
    provider("anthropic")
    assert config.model_for("generation") == "claude-sonnet-5-5"
    assert config.model_for("router") == "claude-haiku-5-5"


def test_ollama_uses_local_model_for_every_role(provider):
    pytest.importorskip("langchain_ollama")
    provider("ollama", OLLAMA_MODEL="qwen2.5:14b", OLLAMA_JUDGE_MODEL="llama3.1:8b")
    assert config.model_for("router") == "qwen2.5:14b"
    assert config.model_for("judge") == "llama3.1:8b"
    m = llm.chat("generation")
    assert type(m).__name__ == "ChatOllama"
    assert m.num_ctx == 16384 and m.temperature == 0


def test_local_models_cost_nothing():
    assert config.cost_usd("qwen2.5:14b", 10_000, 2_000) == 0.0


def test_salvage_keeps_the_valid_fields():
    from pydantic import ValidationError

    from automind.agents.llm import StructuredOutputError, salvage
    from automind.sql.inventory import InventoryFilter

    data = {"body_types": ["SUV"], "fuel_types": ["Electric"], "max_price": 15000}
    try:
        InventoryFilter.model_validate(data)
    except ValidationError as e:
        f, dropped = salvage(InventoryFilter, StructuredOutputError(str(e), data, e))
    assert dropped == ["fuel_types"]
    assert f.body_types == ["SUV"] and f.max_price == 15000 and f.fuel_types is None
