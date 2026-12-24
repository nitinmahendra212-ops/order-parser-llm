from datetime import date

import pytest

from orderparser.metrics import PRF, EvalItem, compute_metrics, field_equal, metrics_by
from orderparser.schema import Order


def order(**kw) -> Order:
    base = {"garment": "blouse", "measurements": [{"name": "bust", "value": 34}, {"name": "waist", "value": 30}]}
    return Order.model_validate({**base, **kw})


def test_perfect_prediction() -> None:
    gold = order(deadline="2026-03-12")
    m = compute_metrics([EvalItem(gold, gold.model_copy())])
    assert m.full_match == 1.0 and m.deadline_accuracy == 1.0
    assert all(v == 1.0 for v in m.field_accuracy.values())
    assert m.measurement_prf == {"precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_measurement_order_does_not_matter() -> None:
    gold = order()
    pred = order(measurements=[{"name": "waist", "value": 30}, {"name": "bust", "value": 34}])
    assert field_equal(gold, pred, "measurements")


def test_partial_measurements() -> None:
    gold = order()
    pred = order(measurements=[{"name": "bust", "value": 34}, {"name": "waist", "value": 31},
                               {"name": "hip", "value": 38}])
    m = compute_metrics([EvalItem(gold, pred)])
    assert m.measurement_prf["precision"] == pytest.approx(1 / 3, abs=1e-3)
    assert m.measurement_prf["recall"] == 0.5
    # Names alone: bust and waist right, hip extra.
    assert m.measurement_name_prf["recall"] == 1.0
    assert m.full_match == 0.0


def test_invalid_output_counts_as_miss() -> None:
    gold = order(deadline=date(2026, 3, 12))
    items = [EvalItem(gold, None, json_valid=False, strict_json=False), EvalItem(gold, gold)]
    m = compute_metrics(items)
    assert m.json_valid == 0.5 and m.schema_valid == 0.5
    assert m.field_accuracy["garment"] == 0.5
    assert m.measurement_prf["recall"] == 0.5
    assert m.deadline_accuracy == 0.5


def test_deadline_accuracy_only_over_gold_deadlines() -> None:
    items = [EvalItem(order(), order(deadline="2026-01-01")), EvalItem(order(deadline="2026-01-02"),
                                                                       order(deadline="2026-01-02"))]
    m = compute_metrics(items)
    assert m.deadline_accuracy == 1.0
    assert m.field_accuracy["deadline"] == 0.5


def test_notes_ignored_and_reference_detail_compared() -> None:
    gold = order(reference={"kind": "link", "detail": "https://pin.it/a"})
    assert field_equal(gold, order(reference={"kind": "link", "detail": "https://pin.it/a"}, notes="x"), "reference")
    assert not field_equal(gold, order(reference={"kind": "link", "detail": "https://pin.it/b"}), "reference")
    assert compute_metrics([EvalItem(gold, gold.model_copy(update={"notes": "urgent"}))]).full_match == 1.0


def test_change_prf() -> None:
    gold = order(changes=[{"action": "shorten", "part": "sleeve", "amount": 1, "unit": "in"}])
    pred = order(changes=[{"action": "shorten", "part": "sleeve", "amount": 1, "unit": "in"},
                          {"action": "add_lining"}])
    assert compute_metrics([EvalItem(gold, pred)]).change_prf["precision"] == 0.5


def test_empty_prf_is_perfect() -> None:
    assert PRF().to_dict() == {"precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_metrics_by_group() -> None:
    items = [EvalItem(order(), order(), group="en"), EvalItem(order(), None, group="hi")]
    by = metrics_by(items)
    assert by["en"].full_match == 1.0 and by["hi"].full_match == 0.0
