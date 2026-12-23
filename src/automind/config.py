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
# Prompt-cache prices as a multiple of the input price. Reads: Anthropic 0.1x (0.05x on Sonnet 5.5
# and Opus 5.5), OpenAI 0.25x on the gpt-4.1 family. Writes: Anthropic 1.25x (5-minute TTL),
# OpenAI caches automatically at no write premium.
CACHE_READ_MULTIPLIER: dict[str, float] = {
    "claude-sonnet-5-5": 0.05, "claude-opus-5-5": 0.05, "claude": 0.1, "gpt-4.1": 0.25,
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
    # Parent-child: search matches chunks, the LLM reads each chunk's parent (whole short
    # document, or its top-level section). parent_max_chars applies at ingest.
    use_parent_context: bool = True
    parent_max_chars: int = 2500

    # Abstain gate: below these, answer "Not covered by the sources."
    # Reranker relevance, 0..1. Low on purpose: it only has to stop clearly unrelated passages, the
    # answer prompt handles the rest. On the golden set (2026-12-23) 0.001 rejects 0 of 189
    # answerable questions and 58 of 68 unanswerable ones; 0.35 would reject 15 good questions.
    min_top_score: float = 0.001
    min_supporting_chunks: int = 1

    # SQL tools
    sql_max_rows: int = 25

    # ---------- Access control (automind/auth.py, automind/access.py) ----------
    # Off for local development: requests run as default_role. In production set
    # AUTH_REQUIRED=true and issue keys with `python -m automind.auth create`.
    auth_required: bool = False
    default_role: str = "staff"
    # Document types each role may retrieve ("*" = all). pricing_policy carries internal rules
    # (discount approval thresholds), so customers do not get it.
    role_doc_types: dict[str, list[str]] = {
        "admin": ["*"],
        "staff": ["*"],
        "customer": ["spec", "manual", "warranty", "review", "review_summary", "inspection",
                     "vehicle_history"],
    }
    ops_roles: list[str] = ["admin", "staff"]   # may read /ops traces (other users' questions)
    rate_limit_per_minute: int = 30

    # ---------- Guardrails (generation/pii.py, generation/guards.py, generation/moderation.py)
    pii_action: str = "redact"            # redact | block | off  (questions and answers)
    # Prompt-injection classifier for the user's question, on top of the regex screen. A Hugging
    # Face text-classification model; empty = regex only. The first use downloads ~740 MB.
    injection_model: str = ""             # e.g. protectai/deberta-v3-base-prompt-injection-v2
    injection_threshold: float = 0.9
    # Toxicity / policy moderation of questions and answers. "openai" uses the free moderation
    # endpoint with OPENAI_API_KEY; empty = off.
    moderation_provider: str = ""
    moderation_model: str = "omni-moderation-latest"

    # ---------- Caching (automind/cache.py) ----------
    prompt_cache: bool = True             # Anthropic cache_control on system prompt + tool loops
    answer_cache: bool = True             # exact match: same question, role and app version
    semantic_cache: bool = False          # similar question; see evals/cache_threshold.py
    semantic_cache_threshold: float = 0.95   # evals/cache_threshold.py
    answer_cache_ttl_hours: int = 24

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


def _by_prefix(table: dict, model: str, default):
    # APIs report dated snapshots ("gpt-4.1-mini-2025-04-14"): fall back to the longest prefix.
    return table.get(model) or next(
        (table[k] for k in sorted(table, key=len, reverse=True) if model.startswith(k + "-")),
        default)


def cost_usd(model: str, input_tokens: int, output_tokens: int, cache_read: int = 0,
             cache_write: int = 0) -> float:
    """input_tokens is the whole prompt; cache_read and cache_write are the parts of it that were
    served from or written to the prompt cache, priced at their own rates."""
    price_in, price_out = _by_prefix(MODEL_PRICES, model, (0.0, 0.0))
    read_x = _by_prefix(CACHE_READ_MULTIPLIER, model, 0.1)
    write_x = 1.25 if model.startswith("claude") else 1.0
    uncached = max(0, input_tokens - cache_read - cache_write)
    return (price_in * (uncached + cache_read * read_x + cache_write * write_x)
            + output_tokens * price_out) / 1_000_000
