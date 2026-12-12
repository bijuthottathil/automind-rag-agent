import pytest

from automind.tools.calculators import (
    aged_price,
    apr_for_score,
    max_term_months,
    monthly_payment,
    out_the_door,
)


def test_aged_markdowns_follow_policy():
    assert aged_price(20000, 10)["price"] == 20000
    assert aged_price(20000, 45)["price"] == 19400
    assert aged_price(20000, 80)["price"] == 18800
    assert aged_price(20000, 120)["markdown_pct"] == 6.0


def test_financing():
    assert apr_for_score(780) == 6.49 and apr_for_score(720) == 7.99
    assert apr_for_score(600) is None
    assert max_term_months(2022) == 72 and max_term_months(2019) == 60
    assert monthly_payment(20000, 0, 40) == 500
    assert monthly_payment(25000, 7.99, 72) == pytest.approx(438.21, abs=0.01)


def test_out_the_door_taxes_after_discount_and_trade():
    o = out_the_door(24999, 7.0, "military", trade_in=5000)
    assert o.taxable_amount == 19499 and o.sales_tax == 1364.93
    assert o.total == round(19499 + 1364.93 + 399, 2)
