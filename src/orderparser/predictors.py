"""Common predictor interface used by the evaluation runner and the API server.

A predictor turns one message into raw text (usually JSON) plus timing, token and cost numbers.
Scoring always goes through ``extract.parse_order`` so every system is judged the same way.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date
from typing import Protocol, runtime_checkable

from orderparser.baseline import RuleBasedParser
from orderparser.prompt import target_text


@dataclass
class Prediction:
    raw: str
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    error: str | None = None  # request failed; raw is empty


@runtime_checkable
class Predictor(Protocol):
    name: str

    def predict(self, message: str, message_date: date) -> Prediction: ...


class BaselinePredictor:
    """Wraps the rule-based parser. It never fails to produce JSON, but can still be wrong."""

    name = "rule_based"

    def __init__(self, parser: RuleBasedParser | None = None) -> None:
        self.parser = parser or RuleBasedParser()

    def predict(self, message: str, message_date: date) -> Prediction:
        start = time.perf_counter()
        try:
            raw = target_text(self.parser.parse(message, message_date))
        except Exception as exc:  # noqa: BLE001 - a crash on one message is a miss, not a failed run
            return Prediction("", (time.perf_counter() - start) * 1000, error=f"{type(exc).__name__}: {exc}")
        return Prediction(raw, (time.perf_counter() - start) * 1000)


class FixedPredictor:
    """Returns canned outputs by message; handy for tests and for re-scoring saved predictions."""

    def __init__(self, outputs: dict[str, str], name: str = "fixed", default: str = "") -> None:
        self.outputs = outputs
        self.name = name
        self.default = default

    def predict(self, message: str, message_date: date) -> Prediction:
        return Prediction(self.outputs.get(message, self.default))
