"""Accuracy metrics for parsed orders.

Each prediction is scored against its gold order. Measurements and changes are compared as sets
of tuples, so the order the model lists them in does not matter. Free-text ``notes`` are ignored.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from orderparser.schema import Order

SCALAR_FIELDS = ("garment", "quantity", "deadline", "reference")


@dataclass
class EvalItem:
    gold: Order
    pred: Order | None  # None when the output was not valid JSON or failed the schema
    json_valid: bool = True
    strict_json: bool = True
    group: str = ""  # e.g. language mix, used for breakdowns


def _measurement_set(order: Order | None) -> set[tuple[str, float, str]]:
    if order is None:
        return set()
    return {(str(m.name), round(m.value, 2), str(m.unit)) for m in order.measurements}


def _change_set(order: Order | None) -> set[tuple[str, str, float | None]]:
    if order is None:
        return set()
    return {(str(c.action), str(c.part), None if c.amount is None else round(c.amount, 2)) for c in order.changes}


def _reference_key(order: Order) -> tuple[str, str | None] | None:
    ref = order.reference
    return None if ref is None else (str(ref.kind), ref.detail)


def field_equal(gold: Order, pred: Order | None, name: str) -> bool:
    if pred is None:
        return False
    if name == "measurements":
        return _measurement_set(gold) == _measurement_set(pred)
    if name == "changes":
        return _change_set(gold) == _change_set(pred)
    if name == "reference":
        return _reference_key(gold) == _reference_key(pred)
    return getattr(gold, name) == getattr(pred, name)


@dataclass
class PRF:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, gold: set[Any], pred: set[Any]) -> None:
        self.tp += len(gold & pred)
        self.fp += len(pred - gold)
        self.fn += len(gold - pred)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def to_dict(self) -> dict[str, float]:
        return {"precision": round(self.precision, 4), "recall": round(self.recall, 4), "f1": round(self.f1, 4)}


@dataclass
class Metrics:
    n: int
    json_valid: float
    json_strict: float
    schema_valid: float
    field_accuracy: dict[str, float]
    measurement_prf: dict[str, float]
    measurement_name_prf: dict[str, float]
    change_prf: dict[str, float]
    deadline_accuracy: float  # over gold orders that have a deadline
    full_match: float
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = {k: v for k, v in self.__dict__.items() if k != "extra"}
        return {**out, **self.extra}


def _rate(flags: Iterable[bool], n: int) -> float:
    return round(sum(flags) / n, 4) if n else 0.0


def compute_metrics(items: Sequence[EvalItem]) -> Metrics:
    n = len(items)
    fields = [*SCALAR_FIELDS, "measurements", "changes"]
    field_acc = {f: _rate((field_equal(it.gold, it.pred, f) for it in items), n) for f in fields}

    meas, meas_names, chg = PRF(), PRF(), PRF()
    for it in items:
        gold_m, pred_m = _measurement_set(it.gold), _measurement_set(it.pred)
        meas.add(gold_m, pred_m)
        meas_names.add({m[0] for m in gold_m}, {m[0] for m in pred_m})
        chg.add(_change_set(it.gold), _change_set(it.pred))

    with_deadline = [it for it in items if it.gold.deadline is not None]
    return Metrics(
        n=n,
        json_valid=_rate((it.json_valid for it in items), n),
        json_strict=_rate((it.strict_json for it in items), n),
        schema_valid=_rate((it.pred is not None for it in items), n),
        field_accuracy=field_acc,
        measurement_prf=meas.to_dict(),
        measurement_name_prf=meas_names.to_dict(),
        change_prf=chg.to_dict(),
        deadline_accuracy=_rate((field_equal(it.gold, it.pred, "deadline") for it in with_deadline), len(with_deadline)),
        full_match=_rate((all(field_equal(it.gold, it.pred, f) for f in fields) for it in items), n),
    )


def metrics_by(items: Sequence[EvalItem], key: Callable[[EvalItem], str] = lambda it: it.group
               ) -> dict[str, Metrics]:
    groups: dict[str, list[EvalItem]] = {}
    for it in items:
        groups.setdefault(key(it), []).append(it)
    return {name: compute_metrics(group) for name, group in sorted(groups.items())}
