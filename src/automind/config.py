from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

# USD per 1M tokens (input, output). Anthropic first-party list prices; update when they change.
MODEL_PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    # OpenAI list prices: check https://openai.com/api/pricing when they change.
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o-mini": (0.15, 0.60),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str = ""
    database_url: str = "postgresql://automind:automind@localhost:5432/automind"

    # Models: Sonnet writes answers, Haiku classifies / rewrites, Sonnet judges evals.
    generation_model: str = "claude-sonnet-5-5"
    router_model: str = "claude-haiku-5-5"
    judge_model: str = "claude-sonnet-5-5"
    generation_effort: str = "medium"     # low | medium | high
    router_effort: str = "low"
    use_refusal_fallback: bool = True     # server-side fallbacks on the answer call

    # Free local alternative: LLM_PROVIDER=ollama runs every role on an open model via Ollama.
    llm_provider: str = "anthropic"       # anthropic | openai | databricks | ollama
    # OpenAI (LLM_PROVIDER=openai). OPENAI_BASE_URL also points it at any OpenAI-compatible API.
    openai_api_key: str = ""
    openai_base_url: str = ""
    openai_model: str = "gpt-4.1-mini"          # answers, agent, judge
    openai_router_model: str = "gpt-4.1-mini"   # routing, query rewrite (4.1-nano is retired)
    # Databricks serving endpoints (LLM_PROVIDER=databricks or EVAL_PROVIDER=databricks), signed
    # in through a Databricks CLI profile in ~/.databrickscfg; the URL comes from the profile.
    databricks_profile: str = ""                # empty = the SDK's default profile / env vars
    databricks_model: str = "databricks-qwen3-next-80b-a3b-instruct"         # answers, agent
    databricks_router_model: str = "databricks-qwen3-next-80b-a3b-instruct"  # routing, rewrite
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"     # routing, answers, agent (qwen2.5:14b: stronger, slower)
    ollama_judge_model: str = ""          # eval judge; empty = same as ollama_model
    ollama_num_ctx: int = 16384           # Ollama's default window (2-4K) would cut off sources

    # Eval judge only (evals/judge.py), separate from the app's models. Empty EVAL_PROVIDER = use
    # the app's judge model. "databricks" uses DATABRICKS_PROFILE; "openai" takes any
    # OpenAI-compatible API through EVAL_BASE_URL and EVAL_API_KEY.
    eval_provider: str = ""               # "" | anthropic | openai | databricks | ollama
    eval_model: str = ""
    eval_base_url: str = ""
    eval_api_key: str = ""

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_max_length: int = 512   # tokens per (query, chunk) pair; chunks are shorter

    # Retrieval knobs (each one is a rung of the experiment ladder in evals/experiments.yaml)
    db_schema: str = "public"            # "naive" holds the fixed-size-chunk index for ablations
    chunk_strategy: str = "section"      # section | fixed
    use_hybrid: bool = True              # False = dense vector search only
    use_metadata_filters: bool = True    # doc type / model / stock filters from intent + question
    use_per_model_retrieval: bool = True # comparisons: one search per model, interleaved
    use_review_summaries: bool = True    # False = per-model review summaries hidden from search
    bm25_k: int = 30
    vector_k: int = 30
    rrf_k: int = 60
    rerank_top_n: int = 8
    use_rewrite: bool = True
    use_reranker: bool = True

    # Abstain gate: below these, answer "Not covered by the sources."
    min_top_score: float = 0.35
    min_supporting_chunks: int = 1

    # SQL tools
    sql_max_rows: int = 25

    # AgentOps / observability (all optional; each exporter no-ops when unset)
    store_traces: bool = True             # persist runs + spans to Postgres
    agentops_api_key: str = ""
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"
    mlflow_tracking_uri: str = ""         # e.g. http://mlflow:5000; enables MLflow tracing
    mlflow_experiment: str = "automind"
    slo_p95_latency_s: float = 8.0
    slo_error_rate: float = 0.02
    slo_cost_per_request_usd: float = 0.02


@lru_cache
def get_settings() -> Settings:
    return Settings()


def provider_for(role: str) -> str:
    """The app's LLM_PROVIDER for every role, except "eval" when EVAL_PROVIDER is set."""
    s = get_settings()
    return s.eval_provider if role == "eval" and s.eval_provider else s.llm_provider


def model_for(role: str) -> str:
    """The model name a role runs on, for the configured provider."""
    s = get_settings()
    if role == "eval":
        return s.eval_model if s.eval_provider else model_for("judge")
    if s.llm_provider == "ollama":
        return (s.ollama_judge_model or s.ollama_model) if role == "judge" else s.ollama_model
    if s.llm_provider == "openai":
        return s.openai_router_model if role == "router" else s.openai_model
    if s.llm_provider == "databricks":
        return s.databricks_router_model if role == "router" else s.databricks_model
    return {"generation": s.generation_model, "router": s.router_model,
            "judge": s.judge_model}[role]


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    # APIs report dated snapshots ("gpt-4.1-mini-2025-04-14"): fall back to the longest prefix.
    price = MODEL_PRICES.get(model) or next(
        (MODEL_PRICES[k] for k in sorted(MODEL_PRICES, key=len, reverse=True)
         if model.startswith(k + "-")), (0.0, 0.0))
    price_in, price_out = price
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000
