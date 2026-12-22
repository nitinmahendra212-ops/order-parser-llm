import random
import re
from datetime import date

import pytest

from orderparser.generate import (
    MEASUREMENTS_BY_GARMENT,
    Example,
    GeneratorConfig,
    _fmt_deadline,
    _ordinal,
    generate_examples,
    render_message,
    sample_order,
)
from orderparser.schema import ChangeAction, Garment, Order


@pytest.fixture(scope="module")
def examples() -> list[Example]:
    return generate_examples(400, seed=7)


def test_deterministic_for_seed() -> None:
    a = [e.to_record() for e in generate_examples(20, seed=11)]
    b = [e.to_record() for e in generate_examples(20, seed=11)]
    c = [e.to_record() for e in generate_examples(20, seed=12)]
    assert a == b
    assert a != c


def test_labels_are_valid_orders(examples) -> None:
    for e in examples:
        assert Order.model_validate(e.to_record()["order"]) == e.order


def test_measurements_match_garment(examples) -> None:
    for e in examples:
        allowed = set(MEASUREMENTS_BY_GARMENT[Garment(e.order.garment)])
        assert {m.name for m in e.order.measurements} <= allowed


def test_measurement_numbers_appear_in_message(examples) -> None:
    for e in examples:
        text = e.message
        for m in e.order.measurements:
            whole = str(int(m.value))
            assert re.search(rf"(?<!\d){whole}(?!\d)", text), (e.message, m)


def test_no_contradictory_sleeve_changes(examples) -> None:
    for e in examples:
        actions = {c.action for c in e.order.changes}
        assert not {ChangeAction.ADD_SLEEVES, ChangeAction.REMOVE_SLEEVES} <= actions
        if actions & {ChangeAction.ADD_SLEEVES, ChangeAction.REMOVE_SLEEVES}:
            assert all(c.part != "sleeve" for c in e.order.changes)


def test_link_reference_url_survives_noise(examples) -> None:
    links = [e for e in examples if e.order.reference and e.order.reference.kind == "link"]
    assert links
    for e in links:
        assert e.order.reference.detail in e.message


def test_deadline_within_range(examples) -> None:
    for e in examples:
        if e.order.deadline is not None:
            assert 0 <= (e.order.deadline - e.message_date).days <= 20


def test_language_mix_reported(examples) -> None:
    mixes = {e.lang_mix for e in examples}
    assert {"en", "hi", "te"} <= {m.split("+")[0] for m in mixes}
    assert any("+" in m for m in mixes)


def test_no_code_mixing_when_disabled() -> None:
    cfg = GeneratorConfig(p_code_mix=0.0)
    for e in generate_examples(50, seed=3, cfg=cfg):
        assert "+" not in e.lang_mix


def test_weekday_deadline_is_next_occurrence() -> None:
    rng = random.Random(0)
    monday = date(2026, 12, 21)
    friday = date(2026, 12, 25)
    seen = set()
    for _ in range(200):
        text = _fmt_deadline(friday, monday, "en", rng).lower()
        seen.add(text)
    assert any("friday" in t or "fri" in t for t in seen)
    # A deadline 10 days out is never expressed as a bare weekday.
    far = date(2026, 12, 31)
    for _ in range(100):
        text = _fmt_deadline(far, monday, "en", rng).lower()
        assert "thursday" not in text and "thu" not in text.split()


@pytest.mark.parametrize("day, expected", [(1, "1st"), (2, "2nd"), (3, "3rd"), (4, "4th"), (11, "11th"), (12, "12th"), (21, "21st"), (23, "23rd")])
def test_ordinal(day, expected) -> None:
    assert _ordinal(day) == expected


def test_render_saree_fall_without_details() -> None:
    order = Order(garment="saree_fall")
    text, langs = render_message(order, date(2026, 3, 1), random.Random(1))
    assert text and langs


def test_sample_order_quantity_and_units() -> None:
    rng = random.Random(5)
    orders = [sample_order(rng, date(2026, 1, 1)) for _ in range(500)]
    assert any(o.quantity > 1 for o in orders)
    for o in orders:
        assert len({m.unit for m in o.measurements}) <= 1
