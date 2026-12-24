from datetime import date
from pathlib import Path

import pytest

from orderparser.dataset import dedup, normalize_message, read_jsonl
from orderparser.generate import generate_examples
from orderparser.schema import Order

PATH = Path(__file__).resolve().parents[1] / "data" / "handwritten" / "test.jsonl"


@pytest.fixture(scope="module")
def records() -> list[dict]:
    return read_jsonl(PATH)


def test_records_are_valid(records) -> None:
    assert len(records) >= 60
    for rec in records:
        order = Order.model_validate(rec["order"])
        msg_date = date.fromisoformat(rec["message_date"])
        if order.deadline is not None:
            assert order.deadline >= msg_date, rec["id"]
        assert rec["lang_mix"].split("+")[0] in ("en", "hi", "te")


def test_ids_and_messages_unique(records) -> None:
    assert len({r["id"] for r in records}) == len(records)
    assert len({normalize_message(r["message"]) for r in records}) == len(records)


def test_covers_every_language(records) -> None:
    primaries = {r["lang_mix"].split("+")[0] for r in records}
    assert primaries == {"en", "hi", "te"}


def test_synthetic_data_excludes_handwritten(records) -> None:
    synthetic = [e.to_record() for e in generate_examples(50, seed=1)]
    leaked = {**records[0], "id": "copy"}
    kept = dedup([*synthetic, leaked], exclude=[r["message"] for r in records])
    assert all(r["id"] != "copy" for r in kept)
