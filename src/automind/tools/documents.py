"""Document retrieval tools shared by the agents (LangChain) and the MCP server."""
from automind import access
from automind.config import get_settings
from automind.db import connection
from automind.retrieval.hybrid import Filters, Hit, cite_tag, expand_to_parents, hybrid_search
from automind.retrieval.rerank import rerank

DOC_TYPES = ["spec", "manual", "warranty", "pricing_policy", "review", "review_summary",
             "inspection", "vehicle_history"]


def format_hits(hits: list[Hit]) -> str:
    if not hits:
        return "NO_RESULTS"
    return "\n\n".join(f"{cite_tag(h)} ({h.doc_type})\n{h.text}" for h in hits)


def find_documents(query: str, doc_types: list[str] | None = None,
                   model_keys: list[str] | None = None, stock_ids: list[str] | None = None,
                   top_n: int = 5) -> list[Hit]:
    hits = rerank(query, hybrid_search(query, Filters(doc_types, model_keys, stock_ids)), top_n)
    hits = [h for h in hits if h.score >= get_settings().min_top_score]
    return expand_to_parents(hits) if get_settings().use_parent_context else hits


def search_documents(query: str, doc_types: list[str] | None = None,
                     model_keys: list[str] | None = None, stock_ids: list[str] | None = None,
                     top_n: int = 5) -> str:
    return format_hits(find_documents(query, doc_types, model_keys, stock_ids, top_n))


def list_sources() -> list[dict]:
    with connection() as conn:
        rows = conn.execute("SELECT source, title, doc_type, model_key, stock_id FROM documents "
                            "WHERE doc_type NOT IN ('inspection', 'vehicle_history') "
                            "AND (%s::text[] IS NULL OR doc_type = ANY(%s)) ORDER BY 1",
                            (access.allowed_doc_types(),) * 2)
        return [dict(zip(("source", "title", "doc_type", "model_key", "stock_id"), r, strict=True))
                for r in rows]


def find_section(source: str, section_contains: str, limit: int = 3) -> list[Hit]:
    with connection() as conn:
        rows = conn.execute(
            """SELECT c.id, d.source, d.title, d.doc_type, c.section_path, c.locator, c.text
               FROM chunks c JOIN documents d ON d.id = c.document_id
               WHERE d.source = %s AND c.section_path ILIKE %s
                 AND (%s::text[] IS NULL OR d.doc_type = ANY(%s)) ORDER BY c.id LIMIT %s""",
            (source, f"%{section_contains}%", *(access.allowed_doc_types(),) * 2,
             limit)).fetchall()
    return [Hit(*r) for r in rows]


def get_section(source: str, section_contains: str, limit: int = 3) -> str:
    return format_hits(find_section(source, section_contains, limit))
