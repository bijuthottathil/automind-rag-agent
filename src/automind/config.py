from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

# USD per 1M tokens (input, output). Anthropic first-party list prices; update when they change.
MODEL_PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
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
    llm_provider: str = "anthropic"       # anthropic | ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"     # routing, answers, agent (qwen2.5:14b: stronger, slower)
    ollama_judge_model: str = ""          # eval judge; empty = same as ollama_model
    ollama_num_ctx: int = 16384           # Ollama's default window (2-4K) would cut off sources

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


def model_for(role: str) -> str:
    """The model name a role runs on, for the configured provider."""
    s = get_settings()
    if s.llm_provider == "ollama":
        return (s.ollama_judge_model or s.ollama_model) if role == "judge" else s.ollama_model
    return {"generation": s.generation_model, "router": s.router_model,
            "judge": s.judge_model}[role]


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = MODEL_PRICES.get(model, (0.0, 0.0))
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000
