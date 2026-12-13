import pytest

from automind import config
from automind.agents import llm


@pytest.fixture
def provider(monkeypatch):
    def set_(name: str, **env: str) -> None:
        monkeypatch.setenv("LLM_PROVIDER", name)
        monkeypatch.setenv("EVAL_PROVIDER", "")   # don't inherit the developer's .env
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


def test_openai_provider(provider):
    provider("openai", OPENAI_API_KEY="sk-test", OPENAI_MODEL="gpt-4.1-mini",
             OPENAI_ROUTER_MODEL="gpt-4.1-nano")
    assert config.model_for("generation") == "gpt-4.1-mini"
    assert config.model_for("router") == "gpt-4.1-nano"
    assert config.model_for("judge") == "gpt-4.1-mini"
    assert type(llm.chat("generation")).__name__ == "ChatOpenAI"


def test_eval_judge_can_use_its_own_endpoint(provider):
    provider("ollama", EVAL_PROVIDER="openai", EVAL_MODEL="databricks-meta-llama-3-3-70b-instruct",
             EVAL_BASE_URL="https://example.cloud.databricks.com/serving-endpoints",
             EVAL_API_KEY="dapi-test")
    assert config.model_for("eval") == "databricks-meta-llama-3-3-70b-instruct"
    assert config.provider_for("judge") == "ollama"     # the app's verifier stays local
    m = llm.chat("eval")
    assert type(m).__name__ == "ChatOpenAI"
    assert str(m.openai_api_base).startswith("https://example.cloud.databricks.com")


def test_databricks_auth_sets_a_fresh_header_per_request():
    import httpx

    class FakeConfig:
        n = 0

        def authenticate(self):
            self.n += 1
            return {"Authorization": f"Bearer t{self.n}"}

    auth = llm.DatabricksAuth(FakeConfig())
    first = auth(httpx.Request("POST", "https://x/serving-endpoints/chat/completions",
                               headers={"Authorization": "Bearer placeholder"}))
    second = auth(httpx.Request("POST", "https://x/serving-endpoints/chat/completions"))
    assert first.headers["Authorization"] == "Bearer t1"
    assert second.headers["Authorization"] == "Bearer t2"


def test_databricks_provider_models(provider):
    provider("databricks", DATABRICKS_MODEL="databricks-llama-4-maverick",
             DATABRICKS_ROUTER_MODEL="databricks-gpt-oss-20b")
    assert config.model_for("generation") == "databricks-llama-4-maverick"
    assert config.model_for("router") == "databricks-gpt-oss-20b"
    assert config.model_for("judge") == "databricks-llama-4-maverick"


def test_eval_judge_defaults_to_the_app_judge(provider):
    provider("anthropic")
    assert config.model_for("eval") == config.model_for("judge")


def test_eval_judge_falls_back_to_the_app_key(provider):
    provider("openai", OPENAI_API_KEY="sk-app", EVAL_PROVIDER="openai", EVAL_MODEL="gpt-4.1",
             EVAL_API_KEY="")
    m = llm.chat("eval")
    assert m.model_name == "gpt-4.1"
    assert m.openai_api_key.get_secret_value() == "sk-app"


def test_dated_snapshot_names_are_priced():
    assert config.cost_usd("gpt-4.1-mini-2025-04-14", 1_000_000, 0) == 0.40
    assert config.cost_usd("gpt-4.1-nano-2025-04-14", 1_000_000, 0) == 0.10
    assert config.cost_usd("gpt-4.1-2025-04-14", 1_000_000, 0) == 2.00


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
