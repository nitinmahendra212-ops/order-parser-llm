from datetime import date

import pytest

from orderparser.schema import Order, json_schema, validate_order


def _payload(**overrides):
    base = {
        "garment": "blouse",
        "measurements": [{"name": "bust", "value": 34}, {"name": "waist", "value": 30, "unit": "in"}],
        "changes": [{"action": "shorten", "part": "sleeve", "amount": 1, "unit": "in"}],
        "deadline": "2026-12-25",
        "reference": {"kind": "photo"},
    }
    base.update(overrides)
    return base


def test_valid_order_round_trips() -> None:
    order, err = validate_order(_payload())
    assert err is None and order is not None
    assert order.deadline == date(2026, 12, 25)
    assert order.quantity == 1
    data = order.to_json_dict()
    assert data["deadline"] == "2026-12-25"
    assert data["measurements"][0] == {"name": "bust", "value": 34.0, "unit": "in"}
    assert Order.model_validate(data) == order


def test_minimal_order_defaults() -> None:
    order = Order(garment="kurta")
    assert order.measurements == [] and order.changes == []
    assert order.deadline is None and order.reference is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"garment": "spacesuit"},
        {"measurements": [{"name": "bust", "value": -2}]},
        {"measurements": [{"name": "bust", "value": 34}, {"name": "bust", "value": 35}]},
        {"changes": [{"action": "dye"}]},
        {"deadline": "next friday"},
        {"colour": "red"},
        {"quantity": 0},
    ],
)
def test_invalid_orders_rejected(overrides) -> None:
    order, err = validate_order(_payload(**overrides))
    assert order is None
    assert err


def test_json_schema_lists_fields() -> None:
    props = json_schema()["properties"]
    assert {"garment", "measurements", "changes", "deadline", "reference", "notes"} <= set(props)


def test_to_json_keeps_unicode() -> None:
    order = Order(garment="blouse", notes="రవిక lining")
    assert "రవిక" in order.to_json()
