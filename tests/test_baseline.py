from datetime import date

import pytest

from orderparser.baseline import RuleBasedParser, parse_number
from orderparser.generate import GeneratorConfig, generate_examples

D = date(2026, 3, 10)  # a Tuesday


@pytest.fixture(scope="module")
def parser() -> RuleBasedParser:
    return RuleBasedParser()


@pytest.mark.parametrize("text, value", [("34", 34.0), ("34.5", 34.5), ("14 1/2", 14.5), ("14½", 14.5),
                                         ("half", 0.5), ("1/2", 0.5), ("aadha", 0.5)])
def test_parse_number(text, value) -> None:
    assert parse_number(text) == value


def test_blouse_with_measurements_and_deadline(parser) -> None:
    order = parser.parse("hi, need a blouse stitched. bust 34, waist 30, shoulder 14.5\nneed it by friday", D)
    assert order.garment == "blouse"
    assert {m.name: m.value for m in order.measurements} == {"bust": 34.0, "waist": 30.0, "shoulder": 14.5}
    assert order.deadline == date(2026, 3, 13)


def test_number_before_label_and_cm(parser) -> None:
    order = parser.parse("kurti banana hai. 92 cm chest / 80cm kamar / 105 cms length", D)
    assert order.garment == "kurta"
    assert {(m.name, m.value, m.unit) for m in order.measurements} == {
        ("bust", 92.0, "cm"), ("waist", 80.0, "cm"), ("length", 105.0, "cm")}


def test_alteration_amount_not_read_as_measurement(parser) -> None:
    order = parser.parse("naa kurta alter cheyyali, sleeve 1 inch short cheyandi, repu kavali", D)
    assert order.measurements == []
    assert [(c.action, c.part, c.amount) for c in order.changes] == [("shorten", "sleeve", 1.0)]
    assert order.deadline == date(2026, 3, 11)


def test_half_inch_amount(parser) -> None:
    order = parser.parse("shorten length by 1/2 inch, fix the zip", D)
    actions = {(c.action, c.part, c.amount) for c in order.changes}
    assert ("shorten", "length", 0.5) in actions and ("repair", "zip", None) in actions


@pytest.mark.parametrize("phrase, expected", [
    ("5th april", date(2026, 4, 5)), ("apr 5", date(2026, 4, 5)), ("5/4", date(2026, 4, 5)),
    ("2 march", date(2027, 3, 2)), ("15 tarikh", date(2026, 3, 15)), ("5 tariku", date(2026, 4, 5)),
    ("kal tak", date(2026, 3, 11)), ("ellundi", date(2026, 3, 12)), ("tuesday", date(2026, 3, 17)),
])
def test_deadline_forms(parser, phrase, expected) -> None:
    assert parser.parse(f"blouse {phrase} chahiye", D).deadline == expected


def test_measurement_fraction_is_not_a_date(parser) -> None:
    order = parser.parse("blouse bust 34 1/2 inch", D)
    assert order.deadline is None
    assert order.measurements[0].value == 34.5


def test_references(parser) -> None:
    link = parser.parse("lehenga like this https://pin.it/abc123", D).reference
    assert link is not None and link.kind == "link" and link.detail == "https://pin.it/abc123"
    assert parser.parse("same as last time, blouse", D).reference.kind == "previous_order"
    assert parser.parse("blouse photo bheja hai", D).reference.kind == "photo"


def test_quantity(parser) -> None:
    assert parser.parse("3 pcs kurti stitch karna hai", D).quantity == 3
    assert parser.parse("blouse x2 please", D).quantity == 2
    assert parser.parse("blouse length 14", D).quantity == 1


def test_unknown_garment_is_other(parser) -> None:
    assert parser.parse("hello, when are you open?", D).garment == "other"


def test_reasonable_accuracy_on_clean_synthetic(parser) -> None:
    examples = generate_examples(300, seed=7, cfg=GeneratorConfig(p_typo=0.0))
    garment = sum(parser.parse(e.message, e.message_date).garment == e.order.garment for e in examples)
    deadline = sum(parser.parse(e.message, e.message_date).deadline == e.order.deadline for e in examples)
    assert garment / len(examples) > 0.9
    assert deadline / len(examples) > 0.9


def test_plural_garment(parser) -> None:
    order = parser.parse("Stitch 2 blouses same as last time", D)
    assert order.garment == "blouse" and order.quantity == 2
    assert parser.parse("4 petticoats kavali", D).quantity == 4
