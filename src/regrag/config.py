from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str = ""
    database_url: str = "postgresql://regrag:regrag@localhost:5432/regrag"

    generation_model: str = "claude-sonnet-5-5"
    rewrite_model: str = "claude-haiku-5-5"
    judge_model: str = "claude-sonnet-5-5"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    # Retrieval knobs (each one is an ablation in the eval report)
    bm25_k: int = 30
    vector_k: int = 30
    rrf_k: int = 60
    rerank_top_n: int = 8
    use_rewrite: bool = True
    use_reranker: bool = True

    # Abstain gate: below these, answer "not covered by the sources"
    min_top_score: float = 0.35
    min_supporting_chunks: int = 2

    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://localhost:3000"


@lru_cache
def get_settings() -> Settings:
    return Settings()
