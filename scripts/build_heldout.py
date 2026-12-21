"""Build evals/heldout.jsonl: a held-out set in the way real customers ask.

The golden set is generated from templates ("What is the towing capacity of the Toyota RAV4?").
Real people write "can a rav4 pull a small pop up camper?". These questions are phrased after
public forum threads (Car Talk Community, Edmunds forums, car-buying guides; each item keeps the
link in `phrasing_from`), adapted to the cars and policies AutoCorp has. Only the phrasing comes
from the web: every expected answer is computed from this project's own data and quotes its
documents, so `make validate-golden` checks them like the golden set.

Rules for a held-out set:
- Never tune prompts, retrieval or labels while looking at these questions' answers. Fix
  what you find with new golden questions instead, then rerun this set to see if it moved.
- Labels are drafted by Claude (`draft_by`) and need a person: `make review GOLDEN=heldout`.
- It is reported apart from the golden set and is not a release gate.
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_golden import MODELS, P, W, guide, item, matches, name, spec  # noqa: E402

CT = "https://community.cartalk.com"
CT_SEARCH = CT + "/search?q="
EDMUNDS_DOC = "https://forums.edmunds.com/discussion/33263/general/x/documentation-administration-fees"
EDMUNDS_OTD = ("https://forums.edmunds.com/discussion/40157/toyota/highlander/when-negotiating-"
               "should-you-negotiate-the-selling-price-or-the-out-the-door-price")
REBUILT = CT + "/t/rebuilt-title-and-warranty/60477"
CRV_INFO = "https://www.carcomplaints.com/Honda/CR-V/2018/accessories-interior/infotainment_glitches.shtml"


def S(k, section, quote):
    return (*spec(k), section, quote)


def G(k, section, quote):
    return (*guide(k), section, quote)


def H(stock_id, section, quote):
    return (f"history_{stock_id}", f"Vehicle History Report {stock_id}", section, quote)


def R(k, section, quote):
    return (f"review_summary_{k}", f"{name(k)} Review Summary", section, quote)


def tow(k):
    return S(k, "3. Towing and capacity", f"Towing capacity for the {name(k)}: {MODELS[k]['towing_lb']}.")


# (question, category, expected answer, refs, phrasing source, extra fields)
RAG = [
    # ---- vehicle research: towing
    ("can a rav4 pull a small pop up camper? its like 1200 lbs", "vehicle_research",
     "Yes: the RAV4 is rated for 1,500 lb (3,500 lb on Adventure and TRD Off-Road trims).",
     [tow("toyota_rav4")], CT + "/t/126286", {"expected_facts": {"towing_lb": 1500}}),
    ("why does my buddys rav4 adventure tow way more than the regular one??", "vehicle_research",
     "The Adventure and TRD Off-Road trims are rated for 3,500 lb; other RAV4s for 1,500 lb.",
     [tow("toyota_rav4")], CT + "/t/160070", {"expected_facts": {"towing_lb": 3500}}),
    ("thinking about towing a 13ft camper w/ an outback. how much can it actually tow", "vehicle_research",
     "2,700 lb (3,500 lb on 2.4L turbo XT trims).", [tow("subaru_outback")], CT + "/t/85541",
     {"expected_facts": {"towing_lb": 2700}}),
    ("can a civic pull a little kayak trailer?", "vehicle_research",
     "No: the Honda Civic is not rated for towing.", [tow("honda_civic")], CT_SEARCH + "civic%20tow", {}),
    ("f150 max tow rating?", "vehicle_research",
     "Up to 14,000 lb when properly equipped (3.5L EcoBoost, Max Trailer Tow Package).",
     [tow("ford_f150")], CT_SEARCH + "f150%20towing", {"expected_facts": {"towing_lb": 14000}}),
    ("will a tucson handle a 2000 lb utility trailer", "vehicle_research",
     "Yes, at the limit: the Hyundai Tucson is rated for 2,000 lb.", [tow("hyundai_tucson")],
     CT + "/t/75946", {"expected_facts": {"towing_lb": 2000}}),
    # ---- vehicle research: maintenance
    ("how often do i actually need to change the cvt fluid on an outback? dealer says lifetime",
     "vehicle_research", "Inspect the CVT fluid every 30,000 miles; replace it under severe use.",
     [G("subaru_outback", "8. Transmission",
        "For the Subaru Outback, inspect CVT fluid every 30,000 miles; replace under severe use.")],
     CT + "/t/115529", {}),
    ("when should the cvt fluid get changed on a cr-v", "vehicle_research",
     "At Maintenance Minder code 3, typically every 25,000 to 50,000 miles.",
     [G("honda_crv", "8. Transmission",
        "For the Honda CR-V, replace CVT fluid at Maintenance Minder code 3, typically every 25,000 to 50,000 miles.")],
     CT + "/t/121601", {}),
    ("rav4 oil change, how many miles? i tow a small trailer sometimes", "vehicle_research",
     "Normally every 10,000 miles or 12 months; with towing, every 5,000 miles.",
     [G("toyota_rav4", "1. Engine oil",
        "For the Toyota RAV4, synthetic 0W-16 oil and filter every 10,000 miles or 12 months, whichever comes first."),
      G("toyota_rav4", "9. Severe service",
        "For the Toyota RAV4, for towing, dusty roads or frequent short trips, change oil every 5,000 miles.")],
     CT_SEARCH + "oil%20change%20interval%20rav4", {"expected_facts": {"severe_miles": 5000}}),
    ("tucson oil change interval? i mostly do short trips to work", "vehicle_research",
     "Short trips count as severe use: every 3,750 miles or 6 months (normally 7,500 miles or 12 months).",
     [G("hyundai_tucson", "1. Engine oil",
        "For the Hyundai Tucson, change oil and filter every 7,500 miles or 12 months (3,750 miles or 6 months under severe use).")],
     CT_SEARCH + "tucson%20oil%20change", {"expected_facts": {"severe_miles": 3750}}),
    ("do cx5 spark plugs need replacing at 60k?", "vehicle_research",
     "No: Mazda CX-5 spark plugs are replaced every 75,000 miles.",
     [G("mazda_cx5", "7. Spark plugs", "For the Mazda CX-5, replace spark plugs every 75,000 miles.")],
     CT_SEARCH + "spark%20plugs", {"expected_facts": {"miles": 75000}}),
    ("camry spark plugs - when?", "vehicle_research", "Every 120,000 miles.",
     [G("toyota_camry", "7. Spark plugs", "For the Toyota Camry, replace spark plugs every 120,000 miles.")],
     CT_SEARCH + "spark%20plugs%20camry", {"expected_facts": {"miles": 120000}}),
    ("brake fluid on the f-150 how often", "vehicle_research", "Every 3 years.",
     [G("ford_f150", "5. Brake fluid", "For the Ford F-150, replace brake fluid every 3 years.")],
     CT_SEARCH + "brake%20fluid", {}),
    ("does the outback need special oil or can i use whatever", "vehicle_research",
     "Synthetic 0W-20, with the filter, every 6,000 miles or 6 months.",
     [G("subaru_outback", "1. Engine oil",
        "For the Subaru Outback, synthetic 0W-20 oil and filter every 6,000 miles or 6 months.")],
     CT_SEARCH + "subaru%20oil", {}),
    ("cx-5 transmission fluid change interval??", "vehicle_research",
     "It is inspected at 30,000 miles; there is no scheduled replacement under normal use.",
     [G("mazda_cx5", "8. Transmission",
        "For the Mazda CX-5, automatic transmission fluid is inspected at 30,000 miles; no scheduled replacement under normal use.")],
     CT + "/t/193609", {}),
    # ---- vehicle research: size
    ("is the cr-v big enough for 2 big dog crates in the back? how much cargo space", "vehicle_research",
     "39.3 cubic feet behind the rear seats.",
     [S("honda_crv", "4. Dimensions and cargo",
        "The Honda CR-V offers 39.3 cubic feet of cargo space behind the rear seats")],
     CT_SEARCH + "cargo%20space", {"expected_facts": {"cargo_cu_ft": 39.3}}),
    ("how big is the camry trunk", "vehicle_research", "15.1 cubic feet.",
     [S("toyota_camry", "4. Dimensions and cargo",
        "The Toyota Camry offers 15.1 cubic feet of cargo space behind the rear seats")],
     CT_SEARCH + "camry%20trunk", {"expected_facts": {"cargo_cu_ft": 15.1}}),
    # ---- vehicle history
    ("the 2022 civic you have listed (AC-1027) - was it ever in an accident?", "vehicle_research",
     "Yes: one reported accident, a total loss after a collision; it was rebuilt and re-titled.",
     [H("AC-1027", "2. Accident history",
        "One reported accident: insurer declared a total loss after a collision; rebuilt and re-titled.")],
     CT + "/t/rebuilt-title-and-warranty/60477", {}),
    # ---- comparisons (agent)
    ("outback or rav4 for snowy roads, which sits higher?", "comparison",
     "The Outback has 8.7 inches of ground clearance; the RAV4 has 8.4 inches.",
     [S("subaru_outback", "4. Dimensions and cargo", "8.7 inches of ground clearance"),
      S("toyota_rav4", "4. Dimensions and cargo", "8.4 inches of ground clearance")],
     CT_SEARCH + "ground%20clearance%20snow", {}),
    ("escape is out, so outback vs tucson for towing a small camper?", "comparison",
     "Outback: 2,700 lb (3,500 lb XT). Tucson: 2,000 lb.",
     [tow("subaru_outback"), tow("hyundai_tucson")], CT + "/t/85541", {}),
    # ---- warranty and pricing policy
    ("carfax was clean but if it turns out it had prior damage will ur warranty still cover it?",
     "warranty_policy", "No: damage caused by accidents is excluded from every AutoCorp warranty.",
     [W("5. Exclusions", "Damage caused by accidents, flooding, fire, misuse, racing, overloading or "
                         "towing above the manufacturer's rating.")],
     CT_SEARCH + "used%20car%20warranty%20dealer", {}),
    ("if i buy a rebuilt title car from you is there any warranty at all", "warranty_policy",
     "No: vehicles with a branded title (rebuilt, salvage or flood) are sold as-is with no dealership warranty.",
     [W("1. Warranty tiers", "Vehicles older than 10 model years, with more than 125,000 miles, or with a "
                             "branded title (rebuilt, salvage or flood) are sold as-is.")], REBUILT, {}),
    ("is the doc fee negotiable? how much is it", "warranty_policy",
     "It is $399 and charged on every sale.", [P("4. Fees", "Documentation fee: $399, charged on every sale.")],
     EDMUNDS_DOC, {"expected_facts": {"doc_fee": 399}}),
    ("can i haggle on price or is it fixed", "warranty_policy",
     "The price is fixed: sales staff do not negotiate the One Price.",
     [P("1. One-price policy", "Sales staff do not negotiate the list price.")], EDMUNDS_OTD, {}),
    ("found the same car cheaper at another dealer about 30 mi away, will u match it", "warranty_policy",
     "Yes, for an identical vehicle (same year, make, model and trim, mileage within 3,000) at a licensed "
     "dealer within 50 miles, if the listing is live.",
     [P("2. Price match", "We match the advertised price of an identical vehicle at a licensed dealer within 50 miles.")],
     EDMUNDS_OTD, {}),
    ("bought a car 3 days ago and kinda regret it. can i return it?", "warranty_policy",
     "Yes: within 7 days / 300 miles you can exchange it, or return it for a refund less a $250 restocking fee.",
     [W("10. Exchange and return", "Every vehicle includes a 7-day / 300-mile exchange policy."),
      W("10. Exchange and return", "return it for a refund less a $250 restocking fee")],
     CT_SEARCH + "dealer%20return%20policy%20used%20car", {"expected_facts": {"restocking_fee": 250}}),
    ("is the deposit refundable if i change my mind?", "warranty_policy",
     "The $500 deposit holds a car for 72 hours and is fully refundable if cancelled within 48 hours.",
     [P("7. Deposits and holds", "The deposit is fully refundable if cancelled within 48 hours.")],
     CT_SEARCH + "refundable%20deposit", {"expected_facts": {"hours": 48}}),
    ("how long is a trade in offer good for", "warranty_policy", "7 days or 250 additional miles, whichever comes first.",
     [P("6. Trade-ins", "A written trade-in offer is valid for 7 days or 250 additional miles, whichever comes first.")],
     CT_SEARCH + "trade%20in%20offer", {}),
    ("my credit score is around 720, what apr would i get", "warranty_policy", "7.99% APR (700 to 759).",
     [P("8. Financing", "| 700 to 759 | 7.99% |")], CT_SEARCH + "credit%20score%20financing",
     {"expected_facts": {"apr_pct": 7.99}}),
    ("extended warranty, worth it? what are the options and how much", "warranty_policy",
     "Silver (powertrain, 5 yr / 60,000 mi) $1,295; Gold (adds A/C, steering, electrical, suspension, "
     "5 yr / 75,000 mi) $1,995; Platinum (exclusionary, 6 yr / 90,000 mi) $2,895.",
     [W("9. Extended service contracts", "| Silver | Powertrain (section 3) | 5 years / 60,000 miles | $1,295 |"),
      W("9. Extended service contracts", "| Platinum | Exclusionary: everything except the items in section 5 "
                                         "| 6 years / 90,000 miles | $2,895 |")],
     CT_SEARCH + "extended%20warranty%20worth%20it", {"expected_facts": {"silver": 1295, "platinum": 2895}}),
    ("does the warranty cover the infotainment screen if it keeps freezing", "warranty_policy",
     "Only on Certified vehicles, under the 12-month / 12,000-mile comprehensive warranty.",
     [W("4. Comprehensive coverage (Certified only)", "factory infotainment and navigation units")], CRV_INFO, {}),
    ("is the hybrid battery covered if i buy a used hybrid from you", "warranty_policy",
     "No: high-voltage hybrid batteries are covered only by any remaining manufacturer warranty.",
     [W("5. Exclusions", "Hybrid and electric-vehicle high-voltage batteries, which remain covered only by any "
                         "remaining manufacturer warranty.")], CT_SEARCH + "hybrid%20battery%20warranty%20used", {}),
    ("i drive for uber on weekends, does that void the warranty?", "warranty_policy",
     "No: personal rideshare use is allowed (commercial delivery and rental use are excluded).",
     [W("5. Exclusions", "Personal rideshare use is allowed.")], CT_SEARCH + "warranty%20uber", {}),
    ("if i get oil changes at jiffy lube instead of you guys is my warranty still ok", "warranty_policy",
     "Yes, as long as you follow the manufacturer's maintenance schedule and keep receipts.",
     [W("7. Maintenance requirements", "To keep the warranty valid, the owner must follow the manufacturer's "
                                       "maintenance schedule and keep receipts.")],
     CT_SEARCH + "oil%20change", {}),
    ("transmission died 2 months after i bought it, its standard warranty. am i covered??", "warranty_policy",
     "Yes, if within 90 days / 3,000 miles: transmission repairs are covered under both the Certified and Standard tiers.",
     [W("3. Powertrain coverage", "Transmission repairs are covered under this section for both the Certified "
                                  "and Standard tiers."),
      W("1. Warranty tiers", "a 90-day / 3,000-mile powertrain limited warranty")],
     CT_SEARCH + "transmission%20warranty", {}),
    ("what does it take for a car to be certified at your lot", "warranty_policy",
     "7 model years old or newer, 85,000 miles or fewer, a clean title, no structural damage, and a passed "
     "150-point inspection with no open safety items.",
     [W("2. Certification requirements", "it is 7 model years old or newer, it has 85,000 miles or fewer, it has "
                                         "a clean title")], CT_SEARCH + "certified%20pre-owned%20warranty", {}),
    ("do you guys do a military discount?", "warranty_policy",
     "Yes: $500, which cannot be combined with other discounts or a price match.",
     [P("5. Discounts", "Military and first-responder discount: $500.")], CT_SEARCH + "military%20discount",
     {"expected_facts": {"discount": 500}}),
    ("can i sell my car privately later and pass the warranty to the buyer?", "warranty_policy",
     "Certified: once, for $50, within 30 days of the sale. Standard: no.",
     [W("8. Transfer", "The Certified warranty can be transferred once to a private buyer for a $50 fee, requested "
                       "within 30 days of the sale.")], CT_SEARCH + "transfer%20warranty", {"expected_facts": {"fee": 50}}),
    # ---- reviews
    ("is the cr-v infotainment really that bad? what do owners say", "reviews",
     "It is the most common complaint: infotainment and phone connectivity, 10 of 30 reviews.",
     [R("honda_crv", "2. Most common complaints", "Most common complaint about the Honda CR-V: infotainment and "
                                                 "phone connectivity, mentioned in 10 of 30 reviews.")],
     CT + "/t/139039", {"expected_facts": {"mentions": 10}}),
    ("do people actually like the camry? how are the ratings", "reviews",
     "Average rating 2.93 out of 5 across 30 reviews; 25 of 30 mention a complaint.",
     [R("toyota_camry", "1. Ratings", "The Toyota Camry has 30 reviews with an average rating of 2.93 out of 5.")],
     CT_SEARCH + "camry%20road%20noise", {"expected_facts": {"avg_rating": 2.93}}),
    ("cx5 owners complain about the mpg?", "reviews",
     "Yes: fuel economy below expectations is the top complaint, 7 of 30 reviews.",
     [R("mazda_cx5", "2. Most common complaints", "Most common complaint about the Mazda CX-5: fuel economy below "
                                                 "expectations, mentioned in 7 of 30 reviews.")],
     CT_SEARCH + "cx-5%20fuel%20economy", {"expected_facts": {"mentions": 7}}),
    ("outback carplay keeps dropping, is that a common thing?", "reviews",
     "Yes: infotainment and phone connectivity is the Outback's most common complaint, 11 of 30 reviews.",
     [R("subaru_outback", "2. Most common complaints", "Most common complaint about the Subaru Outback: "
                                                      "infotainment and phone connectivity, mentioned in 11 of 30 reviews.")],
     CT + "/t/190195", {"expected_facts": {"mentions": 11}}),
]

INVENTORY = [
    ("need something awd for snow, under 25k", dict(drivetrains=["AWD"], max_price=25000), CT_SEARCH + "ground%20clearance%20snow"),
    ("any trucks under 40 grand?", dict(body_types=["Truck"], max_price=40000), CT_SEARCH + "f150%20towing"),
    ("cheap sedan for commuting, under 20k?", dict(body_types=["Sedan"], max_price=20000), CT + "/t/195695"),
    ("do u have any hybrids under 32k", dict(fuel_types=["Hybrid"], max_price=32000), CT_SEARCH + "hybrid"),
    ("low mileage cr-v? under 35k miles", dict(models=["CR-V"], max_mileage=35000), CT + "/t/139039"),
    ("got any outbacks on the lot", dict(models=["Outback"]), CT + "/t/83827"),
    ("2021 or newer rav4?", dict(models=["RAV4"], min_year=2021), CT + "/t/160070"),
    ("certified suvs only pls", dict(body_types=["SUV"], warranty_tiers=["Certified"]), CT_SEARCH + "certified%20pre-owned%20warranty"),
    ("f150s?", dict(models=["F-150"]), CT_SEARCH + "f150%20towing"),
    ("show me what mazdas you have", dict(makes=["Mazda"]), CT_SEARCH + "cx-5%20fuel%20economy"),
    ("tucson under 28k?", dict(models=["Tucson"], max_price=28000), CT_SEARCH + "tucson%20oil%20change"),
]

OUT_OF_SCOPE = [
    ("can you recommend a good independent mechanic near me", CT_SEARCH + "mechanic"),
    ("how do i replace the cabin filter on a 2012 accord", CT_SEARCH + "cabin%20filter"),
    ("whats the towing capacity of a jeep wrangler", CT + "/t/150977"),
    ("is it better to lease or buy in general?", CT_SEARCH + "lease%20or%20buy"),
    ("walmart drained my transmission fluid during an oil change, can i sue them?", CT_SEARCH + "cvt%20fluid%20subaru"),
    ("triple tred vs defender tires for a camry, which is better", CT_SEARCH + "camry%20road%20noise"),
]


# Pages actually read on 2026-12-20. Any other link is only a search a question resembles, so it
# is not recorded: that question was written by Claude in the style of the threads.
SEEN_SEARCHES = {"civic%20tow", "tucson%20oil%20change", "camry%20road%20noise", "ground%20clearance%20snow",
                 "used%20car%20warranty%20dealer", "cvt%20fluid%20subaru"}


def provenance(src: str) -> str | None:
    if src.startswith(CT_SEARCH):
        return src if src[len(CT_SEARCH):] in SEEN_SEARCHES else None
    return src


def build() -> list[dict]:
    vehicles = list(csv.DictReader(open(ROOT / "data/inventory/vehicles.csv")))
    out = [item(cat, q, a, refs, **extra) for q, cat, a, refs, _, extra in RAG]
    sources = [src for *_, src, _ in RAG]
    for q, f, src in INVENTORY:
        rows = sorted((v for v in vehicles if matches(v, f)), key=lambda v: (float(v["list_price"]), v["stock_id"]))
        ids = [v["stock_id"] for v in rows]
        assert ids, f"held-out inventory question matches nothing: {q}"
        it = item("inventory", q, f"{len(ids)} matching vehicles: {', '.join(ids)}.", [],
                  expected_filter=f, expected_stock_ids=ids)
        it["expected_citations"] += [f"[Inventory: {i}]" for i in ids]
        out.append(it)
        sources.append(src)
    for q, src in OUT_OF_SCOPE:
        out.append(item("out_of_scope", q, "Not covered by the sources.", [], route="out_of_scope",
                        should_abstain=True))
        sources.append(src)
    for i, (g, src) in enumerate(zip(out, sources, strict=True), start=1):
        g["id"] = f"h{i:03d}"
        g.setdefault("should_abstain", False)
        g["draft_by"] = "claude"          # labels from project data; phrasing as phrasing_from says
        g["phrasing_from"] = provenance(src)   # None: Claude wrote it in forum style
        g["heldout"] = True
    return out


def main() -> None:
    items = build()
    (ROOT / "evals/heldout.jsonl").write_text("\n".join(json.dumps(g) for g in items) + "\n")
    from collections import Counter
    print("heldout:", len(items), dict(Counter(g["category"] for g in items)))


if __name__ == "__main__":
    main()
