"""Retrieval tools shared by the agents (LangChain) and the MCP server."""
from regrag.db import connection
from regrag.retrieval.hybrid import Hit, hybrid_search
from regrag.retrieval.rerank import rerank


def cite_tag(h: Hit) -> str:
    same = h.page_start == h.page_end
    pages = f"p. {h.page_start}" if same else f"pp. {h.page_start}-{h.page_end}"
    return f"[{h.source}, {pages}]"


def format_hits(hits: list[Hit]) -> str:
    if not hits:
        return "NO_RESULTS"
    return "\n\n".join(f"{cite_tag(h)} {h.section_path}\n{h.text}" for h in hits)


def search_regulations(query: str, sources: list[str] | None = None, top_n: int = 5) -> str:
    hits = rerank(query, hybrid_search(query, sources), top_n)
    return format_hits([h for h in hits if h.score >= 0.2])


def list_sources() -> list[str]:
    with connection() as conn:
        return [r[0] for r in conn.execute("SELECT DISTINCT source FROM documents ORDER BY 1")]


def get_section(source: str, section_contains: str, limit: int = 3) -> str:
    with connection() as conn:
        rows = conn.execute(
            """SELECT c.id, d.source, c.section_path, c.page_start, c.page_end, c.text
               FROM chunks c JOIN documents d ON d.id = c.document_id
               WHERE d.source = %s AND c.section_path ILIKE %s
               ORDER BY c.page_start LIMIT %s""",
            (source, f"%{section_contains}%", limit)).fetchall()
    return format_hits([Hit(*r) for r in rows])
