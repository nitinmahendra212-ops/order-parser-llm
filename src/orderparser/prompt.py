"""Prompt and chat formatting shared by training and inference.

Training and inference must build exactly the same prompt, so both go through ``build_messages``.
The target is a compact JSON object with default values left out, which keeps outputs short for a
small model and still validates back to the same ``Order``.
"""

from __future__ import annotations

import json
from datetime import date
from enum import Enum
from typing import Any, Protocol

from orderparser.schema import ChangeAction, ChangePart, Garment, MeasurementName, Order, ReferenceKind

ChatMessage = dict[str, str]


def _values(enum: type[Enum]) -> str:
    return ", ".join(e.value for e in enum)


SYSTEM_PROMPT = f"""You convert tailoring order messages into JSON. Messages may mix English, Hindi and Telugu.
Reply with one JSON object and nothing else. Fields:
- garment (required): one of {_values(Garment)}
- quantity: integer, default 1
- measurements: list of {{name, value, unit}}; name one of {_values(MeasurementName)}; unit "in" (default) or "cm"
- changes: list of {{action, part, amount, unit}}; action one of {_values(ChangeAction)}; part one of {_values(ChangePart)} (default whole)
- deadline: ISO date YYYY-MM-DD, resolved against the message date; a weekday means its next occurrence
- reference: {{kind, detail}}; kind one of {_values(ReferenceKind)}; detail is the URL for links
- notes: anything important that fits nowhere else
Leave out fields that are not mentioned."""


def user_content(message: str, message_date: date) -> str:
    return f"Message date: {message_date.isoformat()} ({message_date.strftime('%A')})\nMessage:\n{message.strip()}"


def build_messages(message: str, message_date: date, system: str = SYSTEM_PROMPT) -> list[ChatMessage]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user_content(message, message_date)}]


def target_dict(order: Order) -> dict[str, Any]:
    return order.model_dump(mode="json", exclude_defaults=True)


def target_text(order: Order) -> str:
    return json.dumps(target_dict(order), ensure_ascii=False, separators=(",", ":"))


def training_example(record: dict[str, Any]) -> dict[str, list[ChatMessage]]:
    """Dataset record -> TRL prompt-completion example, so the loss is on the JSON only."""
    order = Order.model_validate(record["order"])
    prompt = build_messages(record["message"], date.fromisoformat(record["message_date"]))
    return {"prompt": prompt, "completion": [{"role": "assistant", "content": target_text(order)}]}


class ChatTokenizer(Protocol):
    def apply_chat_template(self, conversation: list[ChatMessage], tokenize: bool = ...,
                            add_generation_prompt: bool = ...) -> Any: ...


def render(messages: list[ChatMessage], tokenizer: ChatTokenizer | None = None,
           add_generation_prompt: bool = True) -> str:
    """Render messages to a single prompt string.

    Uses the tokenizer's chat template when given. The plain fallback is only for models without
    a template and for tests.
    """
    if tokenizer is not None:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
    text = "".join(f"<|{m['role']}|>\n{m['content']}\n" for m in messages)
    return text + ("<|assistant|>\n" if add_generation_prompt else "")
