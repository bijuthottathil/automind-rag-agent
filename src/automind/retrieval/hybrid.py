"""Hybrid search over one Postgres: full-text (BM25-like) + pgvector, fused with RRF.
Metadata filters (document type, model, stock number) narrow both searches."""
from dataclasses import dataclass, field

from automind.config import get_settings
from automind.db import connection
from automind.retrieval.embed import embed_query
from automind.retrieval.fusion import rrf


@dataclass
class Filters:
    doc_types: list[str] | None = None
    model_keys: list[str] | None = None
    stock_ids: list[str] | None = None

    def params(self) -> dict:
        hidden = None if get_settings().use_review_summaries else ["review_summary"]
        return {"dt": self.doc_types or None, "mk": self.model_keys or None,
                "sk": self.stock_ids or None, "ex": hidden}


WHERE = """(%(dt)s::text[] IS NULL OR d.doc_type = ANY(%(dt)s))
       AND (%(mk)s::text[] IS NULL OR d.model_key = ANY(%(mk)s) OR d.model_key IS NULL)
       AND (%(sk)s::text[] IS NULL OR d.stock_id = ANY(%(sk)s))
       AND (%(ex)s::text[] IS NULL OR d.doc_type <> ALL(%(ex)s))"""


@dataclass
class Hit:
    chunk_id: int
    source: str
    title: str
    doc_type: str
    section_path: str
    locator: str
    text: str
    score: float = 0.0
    extra: dict = field(default_factory=dict)


def cite_tag(h: Hit) -> str:
    """[Title § 3. Powertrain coverage] for markdown, [Title, p. 41] for PDFs."""
    sep = " " if h.locator.startswith("§") else ", "
    return f"[{h.title}{sep}{h.locator}]"


def keyword_search(query: str, k: int, f: Filters) -> list[int]:
    with connection() as conn:
        rows = conn.execute(
            f"""SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id
               WHERE c.tsv @@ websearch_to_tsquery('english', %(q)s) AND {WHERE}
               ORDER BY ts_rank_cd(c.tsv, websearch_to_tsquery('english', %(q)s)) DESC
               LIMIT %(k)s""",
            {"q": query, "k": k, **f.params()}).fetchall()
    return [r[0] for r in rows]


def vector_search(query: str, k: int, f: Filters) -> list[int]:
    with connection() as conn:
        rows = conn.execute(
            f"""SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id
               WHERE {WHERE} ORDER BY c.embedding <=> %(v)s LIMIT %(k)s""",
            {"v": embed_query(query), "k": k, **f.params()}).fetchall()
    return [r[0] for r in rows]


def fetch_hits(ids_scores: list[tuple[int, float]]) -> list[Hit]:
    if not ids_scores:
        return []
    with connection() as conn:
        rows = conn.execute(
            """SELECT c.id, d.source, d.title, d.doc_type, c.section_path, c.locator, c.text
               FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id = ANY(%s)""",
            ([i for i, _ in ids_scores],)).fetchall()
    by_id = {r[0]: Hit(*r) for r in rows}
    out = []
    for i, s in ids_scores:
        if i in by_id:
            by_id[i].score = s
            out.append(by_id[i])
    return out


def hybrid_search(query: str, f: Filters | None = None) -> list[Hit]:
    s, f = get_settings(), f or Filters()
    dense = vector_search(query, s.vector_k, f)
    if not s.use_hybrid:
        return fetch_hits([(i, 1.0 / (s.rrf_k + r)) for r, i in enumerate(dense, start=1)])
    fused = rrf([keyword_search(query, s.bm25_k, f), dense], k=s.rrf_k)
    return fetch_hits(fused[: max(s.bm25_k, s.vector_k)])
