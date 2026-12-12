"""Document retrieval tools shared by the agents (LangChain) and the MCP server."""
from automind.db import connection
from automind.retrieval.hybrid import Filters, Hit, cite_tag, hybrid_search
from automind.retrieval.rerank import rerank

DOC_TYPES = ["spec", "manual", "warranty", "pricing_policy", "review", "review_summary",
             "inspection", "vehicle_history"]


def format_hits(hits: list[Hit]) -> str:
    if not hits:
        return "NO_RESULTS"
    return "\n\n".join(f"{cite_tag(h)} ({h.doc_type})\n{h.text}" for h in hits)


def search_documents(query: str, doc_types: list[str] | None = None,
                     model_keys: list[str] | None = None, stock_ids: list[str] | None = None,
                     top_n: int = 5) -> str:
    hits = rerank(query, hybrid_search(query, Filters(doc_types, model_keys, stock_ids)), top_n)
    return format_hits([h for h in hits if h.score >= 0.2])


def list_sources() -> list[dict]:
    with connection() as conn:
        rows = conn.execute("SELECT source, title, doc_type, model_key, stock_id FROM documents "
                            "WHERE doc_type NOT IN ('inspection', 'vehicle_history') ORDER BY 1")
        return [dict(zip(("source", "title", "doc_type", "model_key", "stock_id"), r, strict=True))
                for r in rows]


def get_section(source: str, section_contains: str, limit: int = 3) -> str:
    with connection() as conn:
        rows = conn.execute(
            """SELECT c.id, d.source, d.title, d.doc_type, c.section_path, c.locator, c.text
               FROM chunks c JOIN documents d ON d.id = c.document_id
               WHERE d.source = %s AND c.section_path ILIKE %s ORDER BY c.id LIMIT %s""",
            (source, f"%{section_contains}%", limit)).fetchall()
    return format_hits([Hit(*r) for r in rows])
