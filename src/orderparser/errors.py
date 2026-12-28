"""Error analysis over a predictions JSONL written by ``evaluate.evaluate``.

Rows hold ``gold`` and ``pred`` orders as JSON dicts (``pred`` is None when parsing failed). Errors
are counted per field and per language mix, and measurement and deadline errors are split into
kinds, which says more than one accuracy number when deciding what to fix.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from datetime import date
from typing import Any

from orderparser.metrics import field_equal
from orderparser.schema import Order

FIELDS = ("garment", "quantity", "measurements", "changes", "deadline", "reference")


def _measurements(order: Order) -> dict[str, tuple[float, str]]:
    return {str(m.name): (round(m.value, 2), str(m.unit)) for m in order.measurements}


def measurement_errors(gold: Order, pred: Order) -> Counter[str]:
    """Counts of missing, spurious, wrong_value and wrong_unit measurements."""
    g, p = _measurements(gold), _measurements(pred)
    out: Counter[str] = Counter()
    out["missing"] = len(g.keys() - p.keys())
    out["spurious"] = len(p.keys() - g.keys())
    for name in g.keys() & p.keys():
        if g[name][1] != p[name][1]:
            out["wrong_unit"] += 1
        elif g[name][0] != p[name][0]:
            out["wrong_value"] += 1
    return +out


def deadline_error(gold: date | None, pred: date | None) -> str | None:
    if gold == pred:
        return None
    if gold is None:
        return "spurious"
    if pred is None:
        return "missing"
    diff = (pred - gold).days
    if abs(diff) == 7:
        return "off_by_week"
    if abs(diff) <= 2:
        return "off_by_1_2_days"
    if pred.year != gold.year:
        return "wrong_year"
    return "wrong_date"


def _rate(n: int, d: int) -> float:
    return round(n / d, 4) if d else 0.0


def analyze(rows: Sequence[dict[str, Any]], max_examples: int = 5) -> dict[str, Any]:
    n = len(rows)
    field_errors: Counter[str] = Counter()
    by_mix: dict[str, Counter[str]] = defaultdict(Counter)
    mix_sizes: Counter[str] = Counter()
    meas: Counter[str] = Counter()
    deadlines: Counter[str] = Counter()
    garments: Counter[str] = Counter()
    changes: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    examples: dict[str, list[Any]] = defaultdict(list)

    def note(kind: str, row: dict[str, Any]) -> None:
        if len(examples[kind]) < max_examples:
            examples[kind].append(row.get("id"))

    for row in rows:
        mix = row.get("lang_mix") or "unknown"
        mix_sizes[mix] += 1
        gold = Order.model_validate(row["gold"])
        if row.get("pred") is None:
            kind = "invalid_json" if not row.get("json_valid") else "schema_invalid"
            failures[kind] += 1
            note(kind, row)
            field_errors.update(FIELDS)
            by_mix[mix].update(FIELDS)
            continue
        pred = Order.model_validate(row["pred"])
        for f in FIELDS:
            if not field_equal(gold, pred, f):
                field_errors[f] += 1
                by_mix[mix][f] += 1
                note(f, row)
        if gold.garment != pred.garment:
            garments[f"{gold.garment}->{pred.garment}"] += 1
        meas.update(measurement_errors(gold, pred))
        if (dl_error := deadline_error(gold.deadline, pred.deadline)) is not None:
            deadlines[dl_error] += 1
        g_act = Counter(str(c.action) for c in gold.changes)
        p_act = Counter(str(c.action) for c in pred.changes)
        changes.update({f"missed:{a}": k for a, k in (g_act - p_act).items()})
        changes.update({f"spurious:{a}": k for a, k in (p_act - g_act).items()})

    return {
        "n": n,
        "parse_failures": dict(failures),
        "field_error_rate": {f: _rate(field_errors[f], n) for f in FIELDS},
        "field_error_rate_by_lang_mix": {
            mix: {"n": mix_sizes[mix], **{f: _rate(by_mix[mix][f], mix_sizes[mix]) for f in FIELDS}}
            for mix in sorted(mix_sizes)
        },
        "measurement_errors": dict(meas.most_common()),
        "deadline_errors": dict(deadlines.most_common()),
        "garment_confusions": dict(garments.most_common(10)),
        "change_errors": dict(changes.most_common(10)),
        "examples": dict(examples),
    }


def worst_lang_mixes(report: dict[str, Any], field: str = "measurements", k: int = 3) -> list[tuple[str, float]]:
    rates: Iterable[tuple[str, float]] = ((m, r[field]) for m, r in report["field_error_rate_by_lang_mix"].items())
    return sorted(rates, key=lambda x: -x[1])[:k]
