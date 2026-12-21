"""Structured retrieval over inventory and reviews.

The model never writes SQL. It fills an InventoryFilter (structured output), and this module
turns the filter into a parameterized query with whitelisted columns and sort orders, run on a
read-only transaction under the automind_reader role (see db.readonly). That keeps the SQL path
safe against prompt injection and makes it exactly testable.
"""
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from automind.agentops import span
from automind.config import get_settings
from automind.db import readonly

BodyType = Literal["SUV", "Sedan", "Truck", "Wagon"]
Drivetrain = Literal["FWD", "AWD", "4WD", "RWD"]
Status = Literal["available", "reserved", "sold"]
Tier = Literal["Certified", "Standard", "As-Is"]
SORTS = {
    "price_asc": "list_price ASC", "price_desc": "list_price DESC",
    "mileage_asc": "mileage ASC", "year_desc": "year DESC, mileage ASC",
    "days_in_stock_desc": "days_in_stock DESC", "mpg_desc": "mpg_hwy DESC",
}
GROUPS = {"body_type", "make", "model", "drivetrain", "fuel_type", "warranty_tier", "year",
          "status", "location"}


class InventoryFilter(BaseModel):
    # Unknown keys are an error, not silently dropped: a model that writes "body_type" instead of
    # "body_types" would otherwise run a much broader query than the user asked for. It also puts
    # additionalProperties: false in the JSON schema, so constrained decoding can't invent keys.
    model_config = ConfigDict(extra="forbid")

    body_types: list[BodyType] | None = Field(None, description="SUV, sedan, truck/pickup, wagon")
    makes: list[str] | None = Field(None, description="brand, e.g. ['Toyota']")
    models: list[str] | None = Field(None, description="model name, e.g. ['RAV4', 'CR-V']")
    drivetrains: list[Drivetrain] | None = Field(None, description="AWD, FWD, 4WD (4x4), RWD")
    fuel_types: list[Literal["Gasoline", "Hybrid"]] | None = None
    min_price: float | None = Field(None, description="USD")
    max_price: float | None = Field(None, description="USD: 'under $30,000' -> 30000")
    max_mileage: int | None = Field(None, description="miles: 'under 40k miles' -> 40000")
    min_year: int | None = Field(None, description="model year: '2023 or newer' -> 2023")
    max_year: int | None = None
    warranty_tiers: list[Tier] | None = Field(None, description="Certified, Standard, As-Is")
    statuses: list[Status] = Field(default_factory=lambda: ["available"])
    sort_by: Literal["price_asc", "price_desc", "mileage_asc", "year_desc",
                     "days_in_stock_desc", "mpg_desc"] = "price_asc"
    limit: int = Field(10, ge=1, le=50)


def build_query(f: InventoryFilter, columns: str = "*") -> tuple[str, dict]:
    where, p = [], {}

    def any_of(col: str, key: str, vals: list | None, ci: bool = False) -> None:
        if vals:
            where.append(f"lower({col}) = ANY(%({key})s)" if ci else f"{col} = ANY(%({key})s)")
            p[key] = [v.lower() for v in vals] if ci else list(vals)

    any_of("body_type", "body", f.body_types)
    any_of("make", "make", f.makes, ci=True)
    any_of("model", "model", f.models, ci=True)
    any_of("drivetrain", "drive", f.drivetrains)
    any_of("fuel_type", "fuel", f.fuel_types)
    any_of("warranty_tier", "tier", f.warranty_tiers)
    any_of("status", "status", f.statuses)
    for col, op, key, val in [("list_price", ">=", "min_price", f.min_price),
                              ("list_price", "<=", "max_price", f.max_price),
                              ("mileage", "<=", "max_mileage", f.max_mileage),
                              ("year", ">=", "min_year", f.min_year),
                              ("year", "<=", "max_year", f.max_year)]:
        if val is not None:
            where.append(f"{col} {op} %({key})s")
            p[key] = val
    clause = " AND ".join(where) or "TRUE"
    return (f"SELECT {columns} FROM vehicles WHERE {clause} ORDER BY {SORTS[f.sort_by]}, stock_id "
            f"LIMIT %(limit)s", {**p, "limit": min(f.limit, get_settings().sql_max_rows)})


def _rows(cur) -> list[dict]:
    cols = [c.name for c in cur.description]
    return [{k: (float(v) if isinstance(v, Decimal) else v) for k, v in zip(cols, r, strict=True)}
            for r in cur.fetchall()]


def search_inventory(f: InventoryFilter) -> list[dict]:
    sql, params = build_query(f)
    with span("search_inventory", kind="sql", filter=f.model_dump(exclude_none=True)) as sp:
        with readonly() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            rows = _rows(cur)
        sp.set(rows=len(rows))
    return rows


def count_inventory(f: InventoryFilter) -> int:
    sql, params = build_query(f.model_copy(update={"limit": 50}), "count(*) OVER () AS n")
    with readonly() as conn:
        row = conn.execute(sql, params).fetchone()
    return int(row[0]) if row else 0


def get_vehicle(stock_id: str) -> dict | None:
    with span("get_vehicle", kind="sql", stock_id=stock_id):
        with readonly() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM vehicles WHERE stock_id = %s", (stock_id.upper(),))
            rows = _rows(cur)
    return rows[0] if rows else None


def inventory_stats(group_by: str = "body_type", f: InventoryFilter | None = None) -> list[dict]:
    if group_by not in GROUPS:
        raise ValueError(f"group_by must be one of {sorted(GROUPS)}")
    f = f or InventoryFilter()
    sql, params = build_query(f.model_copy(update={"limit": 50, "sort_by": "price_asc"}))
    inner = sql.split(" ORDER BY ")[0]
    agg = (f"SELECT {group_by} AS grp, count(*) AS vehicles, round(avg(list_price)) AS avg_price, "
           f"min(list_price) AS min_price, round(avg(mileage)) AS avg_mileage, "
           f"round(avg(days_in_stock)) AS avg_days_in_stock FROM ({inner}) v "
           f"GROUP BY {group_by} ORDER BY vehicles DESC, grp")
    with span("inventory_stats", kind="sql", group_by=group_by):
        with readonly() as conn, conn.cursor() as cur:
            cur.execute(agg, params)
            return _rows(cur)


def review_stats(model_keys: list[str] | None = None, top: int = 3) -> list[dict]:
    """Per model: review count, average rating and the most common complaint categories."""
    with span("review_stats", kind="sql", model_keys=model_keys):
        with readonly() as conn, conn.cursor() as cur:
            cur.execute(
                """SELECT model_key, make, model, count(*) AS reviews,
                          round(avg(rating)::numeric, 2) AS avg_rating,
                          avg((complaint_category <> 'none')::int) AS complaint_share
                   FROM reviews WHERE (%(mk)s::text[] IS NULL OR model_key = ANY(%(mk)s))
                   GROUP BY 1, 2, 3 ORDER BY 1""", {"mk": model_keys})
            models = _rows(cur)
            cur.execute(
                """SELECT model_key, complaint_category, count(*) AS n FROM reviews
                   WHERE complaint_category <> 'none'
                     AND (%(mk)s::text[] IS NULL OR model_key = ANY(%(mk)s))
                   GROUP BY 1, 2 ORDER BY 1, 3 DESC, 2""", {"mk": model_keys})
            cats = _rows(cur)
    for m in models:
        m["top_complaints"] = [{"category": c["complaint_category"], "mentions": c["n"]}
                               for c in cats if c["model_key"] == m["model_key"]][:top]
    return models


def inventory_tag(stock_id: str) -> str:
    return f"[Inventory: {stock_id}]"


def format_rows(rows: list[dict]) -> str:
    if not rows:
        return "NO_MATCHING_VEHICLES"
    keep = ("year", "make", "model", "trim", "body_type", "drivetrain", "fuel_type", "mileage",
            "list_price", "warranty_tier", "status", "days_in_stock", "exterior_color")
    # A non-clean title explains a tier (a rebuilt 2022 car is as-is), so it is shown only then.
    return "\n".join(f"{inventory_tag(r['stock_id'])} " + ", ".join(f"{k}={r[k]}" for k in keep)
                     + (f", title_status={r['title_status']}"
                        if r.get("title_status") not in (None, "", "Clean") else "")
                     for r in rows)
