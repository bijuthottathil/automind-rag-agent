"""Hybrid search over one Postgres: full-text (BM25-like) + pgvector, fused with RRF."""
from dataclasses import dataclass

from regrag.config import get_settings
from regrag.db import connection
from regrag.retrieval.embed import embed_query
from regrag.retrieval.fusion import rrf


@dataclass
class Hit:
    chunk_id: int
    source: str
    section_path: str
    page_start: int
    page_end: int
    text: str
    score: float = 0.0


def keyword_search(query: str, k: int, sources: list[str] | None = None) -> list[int]:
    with connection() as conn:
        rows = conn.execute(
            """SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id
               WHERE c.tsv @@ websearch_to_tsquery('english', %(q)s)
                 AND (%(src)s::text[] IS NULL OR d.source = ANY(%(src)s))
               ORDER BY ts_rank_cd(c.tsv, websearch_to_tsquery('english', %(q)s)) DESC
               LIMIT %(k)s""",
            {"q": query, "k": k, "src": sources}).fetchall()
    return [r[0] for r in rows]


def vector_search(query: str, k: int, sources: list[str] | None = None) -> list[int]:
    with connection() as conn:
        rows = conn.execute(
            """SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id
               WHERE (%(src)s::text[] IS NULL OR d.source = ANY(%(src)s))
               ORDER BY c.embedding <=> %(v)s LIMIT %(k)s""",
            {"v": embed_query(query), "k": k, "src": sources}).fetchall()
    return [r[0] for r in rows]


def fetch_hits(ids_scores: list[tuple[int, float]]) -> list[Hit]:
    if not ids_scores:
        return []
    ids = [i for i, _ in ids_scores]
    with connection() as conn:
        rows = conn.execute(
            """SELECT c.id, d.source, c.section_path, c.page_start, c.page_end, c.text
               FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id = ANY(%s)""",
            (ids,)).fetchall()
    by_id = {r[0]: Hit(*r) for r in rows}
    out = []
    for i, s in ids_scores:
        if i in by_id:
            by_id[i].score = s
            out.append(by_id[i])
    return out


def hybrid_search(query: str, sources: list[str] | None = None) -> list[Hit]:
    s = get_settings()
    fused = rrf([keyword_search(query, s.bm25_k, sources),
                 vector_search(query, s.vector_k, sources)], k=s.rrf_k)
    return fetch_hits(fused[: max(s.bm25_k, s.vector_k)])
