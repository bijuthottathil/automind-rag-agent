"""Structured pipeline: load inventory and review CSVs into Postgres (idempotent upsert).

Usage: python -m automind.ingest.structured
"""
import csv
from collections import Counter
from pathlib import Path

from automind.db import connection

ROOT = Path(__file__).parents[3]
INVENTORY = ROOT / "data" / "inventory"

VEHICLE_COLS = ["stock_id", "vin", "year", "make", "model", "trim", "model_key", "body_type",
                "drivetrain", "fuel_type", "engine", "transmission", "mpg_city", "mpg_hwy",
                "mileage", "exterior_color", "list_price", "days_in_stock", "status", "location",
                "title_status", "structural_damage", "warranty_tier"]
REVIEW_COLS = ["review_id", "model_key", "make", "model", "year", "rating",
               "complaint_category", "text"]


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _coerce(row: dict) -> dict:
    out = dict(row)
    if "structural_damage" in out:
        out["structural_damage"] = str(out["structural_damage"]).lower() == "true"
    return out


def upsert(table: str, key: str, cols: list[str], rows: list[dict]) -> int:
    sets = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c != key)
    sql = (f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))}) "
           f"ON CONFLICT ({key}) DO UPDATE SET {sets}")
    with connection() as conn, conn.cursor() as cur:
        cur.executemany(sql, [[_coerce(r)[c] for c in cols] for r in rows])
        conn.commit()
    return len(rows)


COMPLAINT_LABELS = {
    "road_noise": "road and wind noise", "infotainment": "infotainment and phone connectivity",
    "fuel_economy": "fuel economy below expectations",
    "transmission_feel": "transmission hesitation",
    "seat_comfort": "seat comfort", "ride_quality": "stiff ride quality",
    "price_value": "price and value", "reliability": "unplanned repairs",
    "cargo_space": "limited cargo space",
}
SUMMARIES = ROOT / "data" / "corpus" / "review_summaries"


def review_summary_docs(reviews: list[dict]) -> dict[str, str]:
    """Aggregate reviews per model into a citable summary document. Questions like "what do
    customers complain about most" need counts across all reviews, which retrieving a handful
    of individual reviews cannot give; this turns the aggregate into retrievable evidence."""
    docs = {}
    for key in sorted({r["model_key"] for r in reviews}):
        rr = [r for r in reviews if r["model_key"] == key]
        name = f"{rr[0]['make']} {rr[0]['model']}"
        n = len(rr)
        avg = round(sum(int(r["rating"]) for r in rr) / n, 2)
        counts = Counter(r["complaint_category"] for r in rr if r["complaint_category"] != "none")
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        (top, top_n) = ranked[0]
        lines = "\n".join(f"{i}. {COMPLAINT_LABELS[c].capitalize()}: {k} of {n} reviews "
                          f"({round(100 * k / n)}%)." for i, (c, k) in enumerate(ranked, start=1))
        docs[key] = (f'---\nsource: "review_summary_{key}"\ntitle: "{name} Review Summary"\n'
                     f'doc_type: "review_summary"\nmodel_key: "{key}"\nsynthetic: true\n---\n\n'
                     f"# {name} Review Summary\n\nAggregated from {n} verified-buyer reviews "
                     f"in the AutoCorp reviews table.\n\n## 1. Ratings\n\nThe {name} has "
                     f"{n} reviews with an average rating of {avg} out of 5. "
                     f"{sum(counts.values())} of {n} reviews mention a complaint.\n\n"
                     f"## 2. Most common complaints\n\nMost common complaint about the {name}: "
                     f"{COMPLAINT_LABELS[top]}, mentioned in {top_n} of {n} reviews.\n\n"
                     f"{lines}\n")
    return docs


def write_review_summaries(reviews: list[dict]) -> int:
    SUMMARIES.mkdir(parents=True, exist_ok=True)
    docs = review_summary_docs(reviews)
    for key, text in docs.items():
        (SUMMARIES / f"{key}.md").write_text(text)
    return len(docs)


def main() -> None:
    reviews = read_csv(INVENTORY / "reviews.csv")
    n_v = upsert("vehicles", "stock_id", VEHICLE_COLS, read_csv(INVENTORY / "vehicles.csv"))
    n_r = upsert("reviews", "review_id", REVIEW_COLS, reviews)
    n_s = write_review_summaries(reviews)
    print(f"vehicles: {n_v}, reviews: {n_r}, review summaries written: {n_s}")


if __name__ == "__main__":
    main()
