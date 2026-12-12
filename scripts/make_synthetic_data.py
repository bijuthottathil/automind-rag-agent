"""Generate the SYNTHETIC AutoCorp dealership dataset (fixed seed, so evals stay stable).

Writes:
  data/inventory/vehicles.csv          structured inventory  -> Postgres `vehicles`
  data/inventory/reviews.csv           customer reviews      -> Postgres `reviews`
  data/corpus/specs/*.md               vehicle specifications (one per model)
  data/corpus/guides/*.md              maintenance guides (one per model)
  data/corpus/inspections/*.md         150-point inspection reports (one per vehicle)
  data/corpus/history/*.md             vehicle history reports (one per vehicle)
  data/corpus/reviews/*.md             review digests (one per model)
  data/manifest.json                   ground-truth facts used by scripts/build_golden.py

None of this is real vehicle, customer or manufacturer data.
"""
import csv
import json
import random
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from catalog import COLORS, COMPLAINT_TEXT, LOCATIONS, MODELS  # noqa: E402

ROOT = Path(__file__).parents[1]
DATA = ROOT / "data"
TODAY = date(2026, 12, 1)
CURRENT_MY = 2026
INSPECTORS = ["J. Alvarez", "M. Chen", "R. Okafor", "S. Patel"]
SEED = 20261201


def frontmatter(**kw) -> str:
    lines = ["---"] + [f"{k}: {json.dumps(v)}" for k, v in kw.items()] + ["---", ""]
    return "\n".join(lines)


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


# ---------- model-level documents ----------

def spec_doc(key: str, m: dict) -> str:
    name = f"{m['make']} {m['model']}"
    mpg = "\n".join(f"| {k} | {c} | {h} |" for k, (c, h) in m["mpg"].items())
    trims = "\n".join(f"- {t} ({d})" for t, d, _ in m["trims"])
    hybrid = f" A hybrid version uses a {m['hybrid_engine']}." if m["hybrid_engine"] else ""
    return frontmatter(source=f"specs_{key}", title=f"{name} Specifications ({m['generation']})",
                       doc_type="spec", model_key=key, synthetic=True) + f"""# {name} Specifications ({m['generation']} generation)

Dealer summary of key specifications for the {m['generation']} {name}. Illustrative figures for the AutoMind AI demo; confirm against the manufacturer's documentation for a specific VIN.

## 1. Powertrain

The {name} uses a {m['engine']}.{hybrid} It is paired with a {m['transmission']}. Body style: {m['body_type']}; seating for {m['seats']}.

## 2. Fuel economy

EPA-style estimates in miles per gallon (city / highway):

| Drivetrain | City | Highway |
|---|---|---|
{mpg}

The fuel tank holds {m['fuel_tank_gal']} gallons.

## 3. Towing and capacity

Towing capacity for the {name}: {m['towing_lb']}.

## 4. Dimensions and cargo

The {name} offers {m['cargo_cu_ft']} cubic feet of cargo space behind the rear seats and {m['ground_clearance_in']} inches of ground clearance.

## 5. Trims commonly stocked at AutoCorp

{trims}
"""


GUIDE_SECTIONS = [("oil", "1. Engine oil"), ("rotation", "2. Tires"), ("cabin_filter", "3. Cabin air filter"),
                  ("engine_filter", "4. Engine air filter"), ("brake_fluid", "5. Brake fluid"),
                  ("coolant", "6. Coolant"), ("spark_plugs", "7. Spark plugs"),
                  ("trans", "8. Transmission"), ("severe", "9. Severe service")]


def guide_doc(key: str, m: dict) -> str:
    name = f"{m['make']} {m['model']}"
    body = "\n\n".join(f"## {title}\n\nFor the {name}, {m['maintenance'][k]}."
                       for k, title in GUIDE_SECTIONS)
    return frontmatter(source=f"guide_{key}", title=f"{name} Maintenance Guide",
                       doc_type="manual", model_key=key, synthetic=True) + f"""# {name} Maintenance Guide ({m['generation']})

AutoCorp Service summary of the recommended maintenance schedule for the {name}. Illustrative dealer summary for the AutoMind AI demo; the owner's manual and any in-vehicle maintenance reminder take precedence.

{body}
"""


# ---------- vehicles ----------

def make_vehicles(rng: random.Random) -> list[dict]:
    vehicles, n = [], 1001
    branded = {1009, 1027, 1044}          # rebuilt titles -> sold as-is
    structural = {1015, 1052}             # structural damage -> not certifiable
    for key, m in MODELS.items():
        for i in range(8):
            year = m["years"][i % len(m["years"])]
            trim, drive, add = m["trims"][i % len(m["trims"])]
            age = CURRENT_MY - year
            miles = max(800, int(age * rng.randint(9000, 14000) + rng.randint(-3000, 3000)))
            if n in (1012, 1036):        # two high-mileage units
                miles = rng.randint(128000, 140000)
            hybrid = "Hybrid" in trim or "PowerBoost" in trim
            fuel = "Hybrid" if hybrid else "Gasoline"
            mpg = m["mpg"]["Hybrid" if hybrid and "Hybrid" in m["mpg"] else drive]
            price = (m["base_price"] + add + (year - min(m["years"])) * 1800
                     - miles // 1000 * 45 + rng.randint(-600, 600))
            price = int(round(price / 100) * 100 - 1)    # e.g. 24,899
            title = "Rebuilt" if n in branded else "Clean"
            v = {
                "stock_id": f"AC-{n}", "vin": f"SYN{n:05d}{rng.randint(10**8, 10**9 - 1)}",
                "year": year, "make": m["make"], "model": m["model"], "trim": trim,
                "model_key": key, "body_type": m["body_type"], "drivetrain": drive,
                "fuel_type": fuel, "engine": m["hybrid_engine"] if hybrid else m["engine"].split(" (")[0],
                "transmission": m["transmission"].split(" (")[0], "mpg_city": mpg[0], "mpg_hwy": mpg[1],
                "mileage": miles, "exterior_color": rng.choice(COLORS), "list_price": price,
                "days_in_stock": rng.randint(3, 115), "status": "available",
                "location": rng.choice(LOCATIONS), "title_status": title,
                "structural_damage": n in structural,
            }
            vehicles.append(v)
            n += 1
    for v in rng.sample(vehicles, 6):
        v["status"] = "reserved"
    for v in rng.sample([v for v in vehicles if v["status"] == "available"], 4):
        v["status"] = "sold"
    return vehicles


def inspect(v: dict, rng: random.Random) -> dict:
    age = CURRENT_MY - v["year"]
    front = round(rng.uniform(4.0, 11.0) - age * 0.3, 1)
    rear = round(rng.uniform(3.5, 10.0) - age * 0.3, 1)
    tread = max(3, rng.randint(5, 10) - age // 3)
    battery = rng.randint(68, 100)
    work = []
    if front < 4.0:
        work.append("replaced front brake pads and resurfaced rotors")
        front = 11.0
    if rear < 3.5:
        work.append("replaced rear brake pads")
        rear = 10.0
    if tread < 5:
        work.append("installed four new tires")
        tread = 10
    if battery < 75:
        work.append("replaced the 12-volt battery")
        battery = 100
    extra = rng.choice(["replaced wiper blades", "replaced the cabin air filter", "performed an alignment",
                        "repaired a windshield chip", "replaced the engine air filter"])
    work.append(extra)
    open_safety = v["stock_id"] in ("AC-1015", "AC-1052")
    return {"inspector": rng.choice(INSPECTORS),
            "date": (TODAY - timedelta(days=v["days_in_stock"] + 2)).isoformat(),
            "front_pad_mm": front, "rear_pad_mm": rear, "tread_32nds": tread,
            "battery_pct": battery, "work": work,
            "result": "Conditional: open safety item" if open_safety else "Pass",
            "open_item": "frame rail repair from a prior collision needs structural review"
            if open_safety else None}


def history(v: dict, rng: random.Random) -> dict:
    age = CURRENT_MY - v["year"]
    owners = 1 if age <= 3 else rng.choice([1, 2, 2, 3])
    usage = rng.choice(["personal", "personal", "personal", "lease", "fleet"])
    if v["structural_damage"]:
        accident = "moderate front-end collision with structural (frame rail) damage, repaired by a body shop"
    elif v["title_status"] == "Rebuilt":
        accident = "insurer declared a total loss after a collision; rebuilt and re-titled"
    else:
        accident = rng.choice([None, None, None, "minor rear bumper damage, no airbag deployment"])
    services = sorted(rng.sample(range(3000, max(4000, v["mileage"]), 5000),
                                 k=min(4, max(1, v["mileage"] // 15000))))
    return {"owners": owners, "usage": usage, "accident": accident, "service_miles": services,
            "title": v["title_status"]}


def certify(v: dict, insp: dict) -> str:
    age = CURRENT_MY - v["year"]
    if age > 10 or v["mileage"] > 125000 or v["title_status"] != "Clean":
        return "As-Is"
    if (age <= 7 and v["mileage"] <= 85000 and not v["structural_damage"]
            and insp["result"] == "Pass"):
        return "Certified"
    return "Standard"


def inspection_doc(v: dict, insp: dict) -> str:
    name = f"{v['year']} {v['make']} {v['model']} {v['trim']}"
    work = "\n".join(f"- {w[0].upper()}{w[1:]}." for w in insp["work"])
    open_item = (f"\n\nOpen safety item: {insp['open_item']}. The vehicle cannot be certified until it is "
                 "resolved." if insp["open_item"] else "")
    return frontmatter(source=f"inspection_{v['stock_id']}", title=f"Inspection Report {v['stock_id']}",
                       doc_type="inspection", stock_id=v["stock_id"], model_key=v["model_key"],
                       synthetic=True) + f"""# 150-Point Inspection Report: {v['stock_id']}

Vehicle: {name}, VIN {v['vin']}, odometer {v['mileage']:,} miles.

## 1. Summary

Inspected by {insp['inspector']} on {insp['date']}. Result: {insp['result']}. Warranty tier: {v['warranty_tier']}.{open_item}

## 2. Brakes

Front brake pads measured {insp['front_pad_mm']} mm and rear brake pads measured {insp['rear_pad_mm']} mm after reconditioning.

## 3. Tires

Tread depth is {insp['tread_32nds']}/32 inch on all four tires after reconditioning.

## 4. Battery and electrical

The 12-volt battery tested at {insp['battery_pct']}% health. All lights, locks and windows operate normally.

## 5. Reconditioning performed

{work}
"""


def history_doc(v: dict, h: dict) -> str:
    accident = (f"One reported accident: {h['accident']}." if h["accident"]
                else "No accidents or damage reported.")
    services = "\n".join(f"- Routine service recorded at {mi:,} miles." for mi in h["service_miles"])
    return frontmatter(source=f"history_{v['stock_id']}", title=f"Vehicle History Report {v['stock_id']}",
                       doc_type="vehicle_history", stock_id=v["stock_id"], model_key=v["model_key"],
                       synthetic=True) + f"""# Vehicle History Report: {v['stock_id']}

{v['year']} {v['make']} {v['model']} {v['trim']}, VIN {v['vin']}.

## 1. Title and ownership

Title status: {h['title']}. Number of previous owners: {h['owners']}. Primary use: {h['usage']}.

## 2. Accident history

{accident}

## 3. Service records

{services}

## 4. Odometer

Last reported odometer reading: {v['mileage']:,} miles. No odometer rollback indicators.
"""


# ---------- reviews ----------

def make_reviews(rng: random.Random) -> list[dict]:
    rows, n = [], 1
    for key, m in MODELS.items():
        cats, weights = zip(*m["complaints"].items(), strict=True)
        for _ in range(30):
            year = rng.choice(m["years"])
            if rng.random() < 0.75:
                cat = rng.choices(cats, weights=weights)[0]
                rating = rng.choice([2, 3, 3, 4])
                text = f"{rng.choice(COMPLAINT_TEXT[cat])} Otherwise we like its {m['praise']}."
            else:
                cat, rating = "none", rng.choice([4, 5, 5])
                text = f"No complaints so far. Great {m['praise']}."
            rows.append({"review_id": f"R-{n:04d}", "model_key": key, "make": m["make"],
                         "model": m["model"], "year": year, "rating": rating,
                         "complaint_category": cat, "text": text})
            n += 1
    return rows


def review_doc(key: str, m: dict, reviews: list[dict]) -> str:
    body = "\n\n".join(f"## Review {r['review_id']}\n\n{r['year']} {m['make']} {m['model']}, "
                       f"rated {r['rating']} of 5. {r['text']}" for r in reviews)
    return frontmatter(source=f"reviews_{key}", title=f"{m['make']} {m['model']} Customer Reviews",
                       doc_type="review", model_key=key, synthetic=True) + f"""# {m['make']} {m['model']} Customer Reviews

Verified-buyer reviews collected by AutoCorp Motors (SYNTHETIC demo data).

{body}
"""


def main() -> None:
    rng = random.Random(SEED)
    for key, m in MODELS.items():
        write(DATA / "corpus" / "specs" / f"{key}.md", spec_doc(key, m))
        write(DATA / "corpus" / "guides" / f"{key}.md", guide_doc(key, m))

    vehicles = make_vehicles(rng)
    manifest = {"_note": "SYNTHETIC ground truth from scripts/make_synthetic_data.py",
                "as_of": TODAY.isoformat(), "vehicles": {}}
    for v in vehicles:
        insp = inspect(v, rng)
        v["warranty_tier"] = certify(v, insp)
        h = history(v, rng)
        write(DATA / "corpus" / "inspections" / f"{v['stock_id']}.md", inspection_doc(v, insp))
        write(DATA / "corpus" / "history" / f"{v['stock_id']}.md", history_doc(v, h))
        manifest["vehicles"][v["stock_id"]] = {"inspection": insp, "history": h}

    fields = list(vehicles[0].keys())
    with open(DATA / "inventory" / "vehicles.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(vehicles)

    reviews = make_reviews(rng)
    with open(DATA / "inventory" / "reviews.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(reviews[0].keys()))
        w.writeheader()
        w.writerows(reviews)
    for key, m in MODELS.items():
        write(DATA / "corpus" / "reviews" / f"{key}.md",
              review_doc(key, m, [r for r in reviews if r["model_key"] == key]))

    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{len(vehicles)} vehicles, {len(reviews)} reviews, "
          f"{sum(1 for _ in (DATA / 'corpus').rglob('*.md'))} corpus documents")


if __name__ == "__main__":
    main()
