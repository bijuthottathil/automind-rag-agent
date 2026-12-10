from regrag.config import get_settings
from regrag.retrieval.hybrid import Hit, hybrid_search
from regrag.retrieval.rerank import rerank
from regrag.retrieval.rewrite import rewrite_query


def retrieve(question: str, sources: list[str] | None = None) -> tuple[str, list[Hit]]:
    s = get_settings()
    query = rewrite_query(question) if s.use_rewrite else question
    hits = hybrid_search(query, sources)
    if s.use_reranker:
        hits = rerank(question, hits, s.rerank_top_n)
    else:
        hits = hits[: s.rerank_top_n]
    return query, hits
