"""Expose AutoMind's tools over the Model Context Protocol.

Any MCP client (Claude Desktop, Claude Code, an IDE, another agent) can then search dealership
documents, query inventory and review statistics, and run the pricing calculators.

Run:  python -m automind.mcp_server                 # stdio
      python -m automind.mcp_server --http          # streamable HTTP on :8765/mcp
"""
import json
import sys

from mcp.server.mcpserver import MCPServer

from automind.sql import inventory as inv
from automind.tools import calculators as calc
from automind.tools import documents as docs

server = MCPServer(
    name="automind",
    instructions="AutoCorp Motors dealership tools: cited document search (specs, maintenance, "
                 "warranty and pricing policy, inspections, history, reviews), read-only "
                 "inventory queries, review statistics and pricing calculators.",
)


@server.tool()
def search_documents(query: str, doc_types: list[str] | None = None,
                     model_keys: list[str] | None = None) -> str:
    """Search dealership documents. Returns passages with citation tags."""
    return docs.search_documents(query, doc_types, model_keys)


@server.tool()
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
def review_stats(model_keys: list[str] | None = None) -> str:
    """Review count, average rating and top complaint categories per model."""
    return json.dumps(inv.review_stats(model_keys), default=str)


@server.tool()
def aged_price(list_price: float, days_in_stock: int) -> dict:
    """Price after the aged-inventory markdown in the pricing policy."""
    return calc.aged_price(list_price, days_in_stock)


@server.tool()
def monthly_payment(principal: float, apr_pct: float, term_months: int) -> dict:
    """Amortized monthly loan payment."""
    return {"monthly_payment": calc.monthly_payment(principal, apr_pct, term_months)}


@server.tool()
def out_the_door_price(vehicle_price: float, tax_rate_pct: float,
                       discount_type: str | None = None, trade_in: float = 0.0) -> dict:
    """Out-the-door total with one optional discount, trade-in, tax and the $399 doc fee."""
    return calc.out_the_door(vehicle_price, tax_rate_pct, discount_type, trade_in).as_dict()


@server.resource("automind://sources")
def sources() -> str:
    """Specification, maintenance, policy and review documents in the index."""
    return json.dumps(docs.list_sources())


if __name__ == "__main__":
    if "--http" in sys.argv:
        server.run(transport="streamable-http", host="0.0.0.0", port=8765)
    else:
        server.run()
