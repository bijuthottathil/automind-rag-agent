"""Who is asking, and which documents they may see.

The API sets the caller's Principal for the request (acting_as). Retrieval reads it at the
lowest layer (retrieval.hybrid.Filters, tools.documents), so every path - the RAG node, the
researcher agents' tools, the MCP server - applies the same document permissions, and no prompt
or tool argument can widen them.

Code that runs outside a request (evals, ingest, the MCP server on stdio) acts as the
configured default role.
"""
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from automind.config import get_settings


@dataclass(frozen=True)
class Principal:
    user_id: str
    role: str


_current: ContextVar[Principal | None] = ContextVar("automind_principal", default=None)


def current() -> Principal:
    return _current.get() or Principal("anon", get_settings().default_role)


@contextmanager
def acting_as(principal: Principal) -> Iterator[Principal]:
    token = _current.set(principal)
    try:
        yield principal
    finally:
        _current.reset(token)


def allowed_doc_types(role: str | None = None) -> list[str] | None:
    """The document types the role may retrieve; None means all. An unknown role gets none."""
    allowed = get_settings().role_doc_types.get(role or current().role, [])
    return None if "*" in allowed else list(allowed)


def can_read_ops(role: str | None = None) -> bool:
    return (role or current().role) in get_settings().ops_roles
