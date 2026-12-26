from datetime import date

from orderparser.errors import analyze, deadline_error, measurement_errors, worst_lang_mixes
from orderparser.schema import Order

GOLD = {"garment": "blouse", "measurements": [{"name": "bust", "value": 34}, {"name": "waist", "value": 30},
                                              {"name": "length", "value": 15}],
        "changes": [{"action": "add_lining"}], "deadline": "2026-03-10"}


def test_measurement_error_kinds() -> None:
    pred = Order.model_validate({"garment": "blouse", "measurements": [
        {"name": "bust", "value": 34}, {"name": "waist", "value": 31}, {"name": "length", "value": 15, "unit": "cm"},
        {"name": "hip", "value": 38}]})
    errs = measurement_errors(Order.model_validate(GOLD), pred)
    assert errs == {"wrong_value": 1, "wrong_unit": 1, "spurious": 1}


def test_deadline_error_kinds() -> None:
    d = date(2026, 3, 10)
    assert deadline_error(d, d) is None
    assert deadline_error(None, d) == "spurious" and deadline_error(d, None) == "missing"
    assert deadline_error(d, date(2026, 3, 17)) == "off_by_week"
    assert deadline_error(d, date(2026, 3, 9)) == "off_by_1_2_days"
    assert deadline_error(d, date(2027, 3, 20)) == "wrong_year"
    assert deadline_error(d, date(2026, 4, 20)) == "wrong_date"


def test_analyze_rows() -> None:
    rows = [
        {"id": "ok", "lang_mix": "en", "gold": GOLD, "pred": GOLD, "json_valid": True},
        {"id": "bad_json", "lang_mix": "hi+en", "gold": GOLD, "pred": None, "json_valid": False},
        {"id": "wrong", "lang_mix": "hi+en", "gold": GOLD, "json_valid": True,
         "pred": {**GOLD, "garment": "kurta", "changes": [], "deadline": "2026-03-17"}},
    ]
    rep = analyze(rows, max_examples=1)
    assert rep["n"] == 3 and rep["parse_failures"] == {"invalid_json": 1}
    assert rep["field_error_rate"]["garment"] == round(2 / 3, 4)
    assert rep["field_error_rate"]["measurements"] == round(1 / 3, 4)
    assert rep["field_error_rate_by_lang_mix"]["en"]["garment"] == 0.0
    assert rep["field_error_rate_by_lang_mix"]["hi+en"] == {
        "n": 2, "garment": 1.0, "quantity": 0.5, "measurements": 0.5, "changes": 1.0, "deadline": 1.0,
        "reference": 0.5}
    assert rep["garment_confusions"] == {"blouse->kurta": 1}
    assert rep["deadline_errors"] == {"off_by_week": 1}
    assert rep["change_errors"] == {"missed:add_lining": 1}
    assert rep["examples"]["garment"] == ["wrong"] and rep["examples"]["invalid_json"] == ["bad_json"]
    assert worst_lang_mixes(rep, "garment", k=1) == [("hi+en", 1.0)]


def test_analyze_empty() -> None:
    assert analyze([])["field_error_rate"]["garment"] == 0.0
