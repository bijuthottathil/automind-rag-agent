"""Expose AutoMind's tools over the Model Context Protocol.

Any MCP client (Claude Desktop, Claude Code, an IDE, another agent) can then search dealership
documents, query inventory and review statistics, and run the pricing calculators.

Run:  python -m automind.mcp_server                 # stdio
      python -m automind.mcp_server --http          # streamable HTTP on :8765/mcp

Auth: the same AutoMind API keys as the REST API (python -m automind.auth create ...), and the
same per-role document permissions, applied inside every tool.
- HTTP: every request needs "Authorization: Bearer am_..."; a missing or revoked key gets 401.
- stdio: the local user starts the process, so there is no handshake. It acts as the owner of
  MCP_API_KEY if set, otherwise as MCP_ROLE (default "customer", the least access).
"""
import asyncio
import json
import os
import sys
from collections.abc import Callable
from functools import wraps
from typing import Any

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer

from automind import access, auth
from automind.access import Principal
from automind.sql import inventory as inv
from automind.tools import calculators as calc
from automind.tools import documents as docs

MCP_URL = os.environ.get("MCP_PUBLIC_URL", "http://localhost:8765")


class ApiKeyVerifier:
    """Accept AutoMind API keys as bearer tokens. The key's owner and role ride on the token,
    so tools never trust a role sent as a tool argument."""

    async def verify_token(self, token: str) -> AccessToken | None:
        p = await asyncio.to_thread(auth.authenticate, token)
        if p is None:
            return None
        return AccessToken(token=token, client_id=p.user_id, subject=p.user_id,
                           scopes=[p.role], claims={"role": p.role})


def caller() -> Principal:
    """Who this tool call acts for: the HTTP bearer key's owner, else the stdio configuration."""
    tok = get_access_token()
    if tok is not None:
        return Principal(tok.client_id, (tok.claims or {}).get("role", "customer"))
    key = os.environ.get("MCP_API_KEY")
    if key:
        p = auth.authenticate(key)
        if p is None:
            raise PermissionError("MCP_API_KEY is unknown or revoked")
        return p
    return Principal("mcp-stdio", os.environ.get("MCP_ROLE", "customer"))


def as_caller(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Run the tool under the caller's role, so retrieval filters documents for that role."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        with access.acting_as(caller()):
            return fn(*args, **kwargs)
    return wrapper


server = MCPServer(
    name="automind",
    # Bearer auth applies to the HTTP transport; stdio has no HTTP layer and ignores it.
    token_verifier=ApiKeyVerifier(),
    auth=AuthSettings(issuer_url=MCP_URL, resource_server_url=f"{MCP_URL}/mcp",
                      validate_token_resource=False),
    instructions="AutoCorp Motors dealership tools: cited document search (specs, maintenance, "
                 "warranty and pricing policy, inspections, history, reviews), read-only "
                 "inventory queries, review statistics and pricing calculators.",
)


@server.tool()
@as_caller
def search_documents(query: str, doc_types: list[str] | None = None,
                     model_keys: list[str] | None = None) -> str:
    """Search dealership documents. Returns passages with citation tags."""
    return docs.search_documents(query, doc_types, model_keys)


@server.tool()
@as_caller
def search_inventory(body_types: list[str] | None = None, drivetrains: list[str] | None = None,
                     makes: list[str] | None = None, models: list[str] | None = None,
                     max_price: float | None = None, max_mileage: int | None = None,
                     min_year: int | None = None, limit: int = 10) -> str:
    """Vehicles in stock matching the filters, with [Inventory: AC-xxxx] tags."""
    f = inv.InventoryFilter(body_types=body_types, drivetrains=drivetrains, makes=makes,
                            models=models, max_price=max_price, max_mileage=max_mileage,
                            min_year=min_year, limit=limit)
    return inv.format_rows(inv.search_inventory(f))


@server.tool()
@as_caller
def review_stats(model_keys: list[str] | None = None) -> str:
    """Review count, average rating and top complaint categories per model."""
    return json.dumps(inv.review_stats(model_keys), default=str)


@server.tool()
@as_caller
def aged_price(list_price: float, days_in_stock: int) -> dict:
    """Price after the aged-inventory markdown in the pricing policy."""
    return calc.aged_price(list_price, days_in_stock)


@server.tool()
@as_caller
def monthly_payment(principal: float, apr_pct: float, term_months: int) -> dict:
    """Amortized monthly loan payment."""
    return {"monthly_payment": calc.monthly_payment(principal, apr_pct, term_months)}


@server.tool()
@as_caller
def out_the_door_price(vehicle_price: float, tax_rate_pct: float,
                       discount_type: str | None = None, trade_in: float = 0.0) -> dict:
    """Out-the-door total with one optional discount, trade-in, tax and the $399 doc fee."""
    return calc.out_the_door(vehicle_price, tax_rate_pct, discount_type, trade_in).as_dict()


@server.resource("automind://sources")
@as_caller
def sources() -> str:
    """Specification, maintenance, policy and review documents in the index."""
    return json.dumps(docs.list_sources())


if __name__ == "__main__":
    if "--http" in sys.argv:
        server.run(transport="streamable-http", host="0.0.0.0", port=8765)
    else:
        server.run()
