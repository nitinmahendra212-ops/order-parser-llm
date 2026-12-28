import json
from datetime import date

from orderparser.generate import generate_examples
from orderparser.prompt import (
    SYSTEM_PROMPT,
    build_messages,
    render,
    target_dict,
    target_text,
    training_example,
)
from orderparser.schema import Garment, Order


def test_system_prompt_lists_all_garments() -> None:
    for g in Garment:
        assert g.value in SYSTEM_PROMPT


def test_user_message_has_date_and_weekday() -> None:
    msgs = build_messages("  blouse 34 by friday ", date(2026, 12, 23))
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert "2026-12-23 (Wednesday)" in msgs[1]["content"]
    assert msgs[1]["content"].endswith("blouse 34 by friday")


def test_target_is_compact_and_round_trips() -> None:
    order = Order(garment="blouse", measurements=[{"name": "bust", "value": 34}], deadline=date(2026, 12, 25))
    assert target_dict(order) == {"garment": "blouse", "measurements": [{"name": "bust", "value": 34.0}],
                                  "deadline": "2026-12-25"}
    assert " " not in target_text(order)
    assert Order.model_validate_json(target_text(order)) == order


def test_training_examples_round_trip() -> None:
    for e in generate_examples(100, seed=4):
        ex = training_example(e.to_record())
        assert [m["role"] for m in ex["prompt"] + ex["completion"]] == ["system", "user", "assistant"]
        assert Order.model_validate(json.loads(ex["completion"][0]["content"])) == e.order


class FakeTokenizer:
    def apply_chat_template(self, conversation, tokenize=True, add_generation_prompt=False):
        assert tokenize is False
        return "|".join(m["role"] for m in conversation) + ("|gen" if add_generation_prompt else "")


def test_render_uses_template_when_given() -> None:
    msgs = build_messages("kurta", date(2026, 1, 1))
    assert render(msgs, FakeTokenizer()) == "system|user|gen"
    plain = render(msgs)
    assert plain.startswith("<|system|>") and plain.endswith("<|assistant|>\n")
    assert not render(msgs, add_generation_prompt=False).endswith("<|assistant|>\n")
