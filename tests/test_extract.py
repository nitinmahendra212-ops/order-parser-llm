import pytest

from orderparser.extract import extract_json, parse_order


def test_clean_json_is_strict() -> None:
    ext = extract_json('{"garment": "blouse"}')
    assert ext.ok and ext.strict and ext.repairs == []


@pytest.mark.parametrize(
    "raw, repair",
    [
        ('```json\n{"garment": "kurta"}\n```', "code_fence"),
        ('Here is the order:\n{"garment": "kurta"}\nHope this helps', "surrounding_text"),
        ("{'garment': 'kurta'}", "single_quotes"),
        ('{"garment": "kurta", "notes": None}', "python_literals"),
        ('{garment: "kurta"}', "unquoted_keys"),
        ('{"garment": "kurta", "changes": [],}', "trailing_commas"),
        ('{"garment": "kurta" // the item\n}', "comments"),
    ],
)
def test_repairs(raw, repair) -> None:
    ext = extract_json(raw)
    assert ext.ok and not ext.strict
    assert ext.data["garment"] == "kurta"
    assert repair in ext.repairs


@pytest.mark.parametrize(
    "raw",
    [
        '{"garment": "blouse", "measurements": [{"name": "bust", "value": 34}, {"name": "wai',
        '{"garment": "blouse", "measurements": [{"name": "bust", "value": 34}',
        '{"garment": "blouse", "notes": "urgent, functi',
        '{"garment": "blouse", "deadline":',
        '{"garment": "blouse",',
    ],
)
def test_truncated_output_is_closed(raw) -> None:
    ext = extract_json(raw)
    assert ext.ok, ext.error
    assert "truncated" in ext.repairs
    assert ext.data["garment"] == "blouse"


def test_apostrophe_inside_double_quotes_survives() -> None:
    ext = extract_json("{\"garment\": 'kurta', \"notes\": \"don't fold\"}")
    assert ext.data == {"garment": "kurta", "notes": "don't fold"}


def test_braces_inside_strings_do_not_confuse_matching() -> None:
    ext = extract_json('{"garment": "other", "notes": "use {gold} thread"} trailing')
    assert ext.data["notes"] == "use {gold} thread"


@pytest.mark.parametrize("raw", ["", "no json here", "[1, 2]", "{not: valid: at all"])
def test_failures(raw) -> None:
    ext = extract_json(raw)
    assert not ext.ok and ext.error


def test_parse_order_normalises_enums_and_nulls() -> None:
    raw = '{"garment": "Blouse", "measurements": [{"name": "Sleeve Length", "value": "6", "unit": "IN"}], "deadline": null}'
    res = parse_order(raw)
    assert res.schema_valid, res.error
    assert res.order.measurements[0].name == "sleeve_length"
    assert res.order.measurements[0].value == 6.0


def test_parse_order_reports_schema_errors() -> None:
    res = parse_order('{"garment": "spacesuit"}')
    assert res.json_valid and not res.schema_valid
    assert "garment" in res.error
    assert not parse_order("sorry, I can't").json_valid


def test_urls_survive_repair() -> None:
    ext = extract_json("{'garment': 'blouse', 'reference': {'kind': 'link', 'detail': 'https://pin.it/aB3x'},}")
    assert ext.data["reference"]["detail"] == "https://pin.it/aB3x"


def test_smart_quotes_are_repaired() -> None:
    ext = extract_json("{\u201cgarment\u201d: \u201ckurta\u201d, \u201cnotes\u201d: \u201cdon\u2019t fold\u201d}")
    assert ext.ok, ext.error
    assert ext.data == {"garment": "kurta", "notes": "don't fold"}
    assert "smart_quotes" in ext.repairs


def test_braces_in_chatter_before_answer_are_skipped() -> None:
    ext = extract_json('Schema: {garment, measurements}. Answer: {"garment": "kurta"}')
    assert ext.ok, ext.error
    assert ext.data == {"garment": "kurta"}
    assert "surrounding_text" in ext.repairs


def test_first_error_kept_when_no_span_parses() -> None:
    ext = extract_json("{not: valid: at all} and {also: : bad}")
    assert not ext.ok
    assert ext.error.startswith("invalid JSON after repair")
