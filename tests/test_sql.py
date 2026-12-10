import pytest
from pydantic import ValidationError

from automind.sql.inventory import InventoryFilter, build_query, format_rows


def test_filter_builds_parameterized_query():
    sql, p = build_query(InventoryFilter(body_types=["SUV"], drivetrains=["AWD"], max_price=30000))
    assert "body_type = ANY(%(body)s)" in sql and "list_price <= %(max_price)s" in sql
    assert p["body"] == ["SUV"] and p["max_price"] == 30000 and p["status"] == ["available"]
    assert "30000" not in sql  # values never interpolated


def test_free_text_cannot_reach_sql():
    sql, p = build_query(InventoryFilter(models=["RAV4'; DROP TABLE vehicles; --"]))
    assert "DROP" not in sql and p["model"] == ["rav4'; drop table vehicles; --"]


def test_enums_and_limits_are_validated():
    with pytest.raises(ValidationError):
        InventoryFilter(body_types=["Spaceship"])
    with pytest.raises(ValidationError):
        InventoryFilter(limit=500)
    with pytest.raises(ValidationError):
        InventoryFilter(sort_by="price; DROP")


def test_rows_carry_inventory_tags():
    row = {"stock_id": "AC-1001", "year": 2021, "make": "Toyota", "model": "RAV4", "trim": "LE",
           "body_type": "SUV", "drivetrain": "AWD", "fuel_type": "Gasoline", "mileage": 1,
           "list_price": 1, "warranty_tier": "Certified", "status": "available",
           "days_in_stock": 1, "exterior_color": "Red"}
    assert format_rows([row]).startswith("[Inventory: AC-1001]")
    assert format_rows([]) == "NO_MATCHING_VEHICLES"
