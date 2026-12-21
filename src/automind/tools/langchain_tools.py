"""LangChain tool wrappers. Docstrings are the tool descriptions the model sees.
Every tool call runs inside an AgentOps span (kind="tool") so latency and errors are traced."""
import json

from langchain_core.tools import tool

from automind.agentops import span
from automind.sql import inventory as inv
from automind.tools import calculators as calc
from automind.tools import documents as docs


def _with_sources(hits: list) -> tuple[str, list]:
    """The text the model reads, and an artifact it never sees: (chunk id, source) per passage,
    so the run can report which documents it retrieved."""
    return docs.format_hits(hits), [(h.chunk_id, h.source) for h in hits]


@tool(response_format="content_and_artifact")
def search_documents(query: str, doc_types: list[str] | None = None,
                     model_keys: list[str] | None = None,
                     stock_ids: list[str] | None = None) -> tuple[str, list]:
    """Search dealership documents. Returns passages with citation tags.
    doc_types: any of spec, manual, warranty, pricing_policy, review, review_summary,
    inspection, vehicle_history.
    model_keys: e.g. toyota_rav4, honda_crv, toyota_camry, honda_civic, ford_f150,
    subaru_outback, mazda_cx5, hyundai_tucson. stock_ids: e.g. AC-1042."""
    with span("search_documents", kind="tool", query=query):
        return _with_sources(docs.find_documents(query, doc_types, model_keys, stock_ids))


@tool
def list_sources() -> str:
    """List the specification, maintenance, policy and review documents available."""
    with span("list_sources", kind="tool"):
        return json.dumps(docs.list_sources())


@tool(response_format="content_and_artifact")
def get_section(source: str, section_contains: str) -> tuple[str, list]:
    """Fetch a section by source id and a phrase from its heading,
    e.g. source='warranty_policy', section_contains='Exclusions'."""
    with span("get_section", kind="tool", source=source):
        return _with_sources(docs.find_section(source, section_contains))


@tool(args_schema=inv.InventoryFilter)
def search_inventory(**filters) -> str:
    """Search vehicles in stock with structured filters (body type, make, model, drivetrain,
    fuel type, price range, max mileage, year range, warranty tier, status, sort, limit).
    Returns one row per vehicle with an [Inventory: AC-xxxx] citation tag."""
    with span("search_inventory_tool", kind="tool"):
        return inv.format_rows(inv.search_inventory(inv.InventoryFilter(**filters)))


@tool
def get_vehicle(stock_id: str) -> str:
    """Full inventory record for one stock number, e.g. AC-1042."""
    with span("get_vehicle_tool", kind="tool", stock_id=stock_id):
        v = inv.get_vehicle(stock_id)
        return inv.format_rows([v]) if v else "NO_SUCH_VEHICLE"


@tool
def inventory_stats(group_by: str = "body_type", statuses: list[str] | None = None) -> str:
    """Counts, average and minimum price, average mileage and days in stock, grouped by one of
    body_type, make, model, drivetrain, fuel_type, warranty_tier, year, status, location."""
    with span("inventory_stats_tool", kind="tool", group_by=group_by):
        f = inv.InventoryFilter(statuses=statuses or ["available"])
        return f"[Inventory stats: {group_by}]\n" + json.dumps(inv.inventory_stats(group_by, f),
                                                               default=str)


@tool
def review_stats(model_keys: list[str] | None = None) -> str:
    """Customer review statistics per model: number of reviews, average rating, share of
    reviews with a complaint and the most common complaint categories."""
    with span("review_stats_tool", kind="tool"):
        rows = inv.review_stats(model_keys)
        return "\n".join(f"[Review stats: {r['model_key']}] " + json.dumps(r, default=str)
                         for r in rows) or "NO_REVIEWS"


@tool
def aged_inventory_price(stock_id: str) -> str:
    """Current price of a vehicle after the aged-inventory markdown in the pricing policy."""
    with span("aged_inventory_price", kind="tool", stock_id=stock_id):
        v = inv.get_vehicle(stock_id)
        if not v:
            return "NO_SUCH_VEHICLE"
        return "[Calculator: aged_price] " + json.dumps(
            {"stock_id": v["stock_id"], **calc.aged_price(v["list_price"], v["days_in_stock"])})


@tool
def financing_quote(principal: float, credit_score: int, model_year: int) -> str:
    """Monthly payment at the standard APR for the credit score and the longest term the
    pricing policy allows for that model year. principal = amount financed in USD."""
    with span("financing_quote", kind="tool"):
        apr = calc.apr_for_score(credit_score)
        term = calc.max_term_months(model_year)
        if apr is None:
            return ("[Calculator: financing_quote] " + json.dumps(
                {"apr_pct": None, "note": "below 640: case by case, minimum 10% down"}))
        return "[Calculator: financing_quote] " + json.dumps(
            {"apr_pct": apr, "term_months": term,
             "monthly_payment": calc.monthly_payment(principal, apr, term)})


@tool
def monthly_payment(principal: float, apr_pct: float, term_months: int) -> str:
    """Amortized monthly loan payment."""
    with span("monthly_payment", kind="tool"):
        return "[Calculator: monthly_payment] " + json.dumps(
            {"monthly_payment": calc.monthly_payment(principal, apr_pct, term_months)})


@tool
def out_the_door_price(vehicle_price: float, tax_rate_pct: float,
                       discount_type: str | None = None, trade_in: float = 0.0) -> str:
    """Out-the-door total: one optional discount (military, first_responder, college_grad),
    trade-in credit, sales tax on the remainder, plus the $399 documentation fee."""
    with span("out_the_door_price", kind="tool"):
        return "[Calculator: out_the_door] " + json.dumps(
            calc.out_the_door(vehicle_price, tax_rate_pct, discount_type, trade_in).as_dict())


RESEARCH_TOOLS = [search_documents, list_sources, get_section, search_inventory, get_vehicle,
                  inventory_stats, review_stats, aged_inventory_price, financing_quote,
                  monthly_payment, out_the_door_price]
