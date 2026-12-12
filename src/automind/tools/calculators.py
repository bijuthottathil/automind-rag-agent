"""Deterministic dealership calculations. The LLM calls these instead of doing arithmetic.
Rules mirror data/corpus/policies/pricing_policy.md."""
from dataclasses import asdict, dataclass

DOC_FEE = 399.0
MARKDOWNS = [(100, 0.06), (75, 0.06), (45, 0.03), (0, 0.0)]   # (min days in stock, markdown)
DISCOUNTS = {"military": 500.0, "first_responder": 500.0, "college_grad": 300.0}
APR_TIERS = [(760, 6.49), (700, 7.99), (640, 10.49)]


def aged_price(list_price: float, days_in_stock: int) -> dict:
    """Price after the aged-inventory markdown (measured from the original list price)."""
    pct = next(p for d, p in MARKDOWNS if days_in_stock >= d)
    return {"list_price": round(list_price, 2), "days_in_stock": days_in_stock,
            "markdown_pct": round(pct * 100, 1), "price": round(list_price * (1 - pct), 2)}


def apr_for_score(credit_score: int) -> float | None:
    """Standard APR for a credit score, or None when the lender decides case by case."""
    return next((apr for floor, apr in APR_TIERS if credit_score >= floor), None)


def max_term_months(model_year: int, current_model_year: int = 2026) -> int:
    return 72 if current_model_year - model_year <= 5 else 60


def monthly_payment(principal: float, apr_pct: float, term_months: int) -> float:
    """Standard amortized loan payment."""
    if term_months <= 0:
        raise ValueError("term_months must be positive")
    r = apr_pct / 100 / 12
    if r == 0:
        return round(principal / term_months, 2)
    return round(principal * r / (1 - (1 + r) ** -term_months), 2)


@dataclass
class OutTheDoor:
    vehicle_price: float
    discount: float
    trade_in: float
    taxable_amount: float
    sales_tax: float
    doc_fee: float
    registration: float
    total: float

    def as_dict(self) -> dict:
        return asdict(self)


def out_the_door(vehicle_price: float, tax_rate_pct: float, discount_type: str | None = None,
                 trade_in: float = 0.0, registration: float = 0.0) -> OutTheDoor:
    """Total due: tax applies after discounts and trade-in credit; the doc fee is always added.
    Only one discount can apply (pricing policy section 5)."""
    discount = DISCOUNTS.get(discount_type or "", 0.0)
    taxable = max(0.0, vehicle_price - discount - trade_in)
    tax = round(taxable * tax_rate_pct / 100, 2)
    total = round(taxable + tax + DOC_FEE + registration, 2)
    return OutTheDoor(round(vehicle_price, 2), discount, round(trade_in, 2), round(taxable, 2),
                      tax, DOC_FEE, round(registration, 2), total)
