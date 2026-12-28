"""Rule-based baseline parser built on the vocabulary tables.

The order of passes matters: the deadline, references and alterations are matched first and cut
out of the text, so their numbers and part words are not read as measurements later.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

from orderparser import vocab
from orderparser.schema import (
    Change,
    ChangeAction,
    ChangePart,
    Garment,
    Measurement,
    MeasurementName,
    Order,
    Reference,
    ReferenceKind,
    Unit,
)

_NUM = r"(?:1/2|½|half|aadha|\d{1,3}(?:\.\d+)?(?:\s?1/2|½)?)"
_UNIT_IN = r"(?:inches|inch|in|\")"
_UNIT_CM = r"(?:cms|cm)"
_UNIT = rf"(?:{_UNIT_CM}|{_UNIT_IN})"
_AMOUNT = rf"{_NUM}\s?{_UNIT}"


def _alt(forms: list[str]) -> str:
    return "|".join(re.escape(f.lower()) for f in sorted(set(forms), key=len, reverse=True))


def _forms(table: dict) -> list[str]:  # type: ignore[type-arg]
    return [f for by_lang in table.values() for forms in by_lang.values() for f in forms]


def parse_number(text: str) -> float:
    text = text.strip().lower()
    if text in ("half", "aadha", "1/2", "½"):
        return 0.5
    half = text.endswith("½") or text.endswith("1/2")
    if half:
        text = text[:-1] if text.endswith("½") else text[:-3]
    return float(text.strip()) + (0.5 if half else 0.0)


def _unit_of(text: str | None) -> Unit | None:
    if not text:
        return None
    return "cm" if re.search(_UNIT_CM + r"$", text.strip()) else "in" if re.search(_UNIT_IN + r"$", text.strip()) else None


class _Text:
    """Lowercased message with spans blanked out once a pass has used them."""

    def __init__(self, message: str) -> None:
        self.s = message.lower()

    def cut(self, start: int, end: int) -> None:
        self.s = self.s[:start] + " " * (end - start) + self.s[end:]


# --------------------------------------------------------------------------- deadline

_REL = {f.lower(): off for off, by_lang in vocab.RELATIVE_DAYS.items() for forms in by_lang.values() for f in forms}
_WEEKDAY = {f.lower(): wd for wd, by_lang in vocab.WEEKDAYS.items() for forms in by_lang.values() for f in forms}
_MONTH = {name: i + 1 for i, names in enumerate(vocab.MONTHS) for name in names}
_MONTH_ALT = _alt(list(_MONTH))
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"

_DEADLINE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("day_month", re.compile(rf"\b{_DAY}[ \t]+({_MONTH_ALT})\b")),
    ("month_day", re.compile(rf"\b({_MONTH_ALT})[ \t]+{_DAY}\b")),
    ("slash", re.compile(r"(?<!\d\s)(?<![\d.])\b(\d{1,2})/(\d{1,2})\b(?!\s?(?:inch|in\b|\"|cm))")),
    ("day_only", re.compile(r"\b(\d{1,2})\s+(?:tarikh|tariku|tareekh)\b")),
    ("relative", re.compile(rf"(?<!\w)(?:{_alt(list(_REL))})(?!\w)")),
    ("weekday", re.compile(rf"\b(?:{_alt(list(_WEEKDAY))})\b")),
]


def _next_on_or_after(today: date, month: int, day: int) -> date | None:
    for year in (today.year, today.year + 1):
        try:
            d = date(year, month, day)
        except ValueError:
            return None
        if d >= today:
            return d
    return None


def find_deadline(text: _Text, today: date) -> date | None:
    for kind, pattern in _DEADLINE_PATTERNS:
        m = pattern.search(text.s)
        if not m:
            continue
        result: date | None
        if kind == "day_month":
            result = _next_on_or_after(today, _MONTH[m.group(2)], int(m.group(1)))
        elif kind == "month_day":
            result = _next_on_or_after(today, _MONTH[m.group(1)], int(m.group(2)))
        elif kind == "slash":
            result = _next_on_or_after(today, int(m.group(2)), int(m.group(1))) if 1 <= int(m.group(2)) <= 12 else None
        elif kind == "day_only":
            day = int(m.group(1))
            month = today.month if day >= today.day else today.month % 12 + 1
            result = _next_on_or_after(today, month, day)
        elif kind == "relative":
            result = today + timedelta(days=_REL[m.group(0)])
        else:
            wd = _WEEKDAY[m.group(0)]
            result = today + timedelta(days=(wd - today.weekday() - 1) % 7 + 1)
        if result is not None:
            text.cut(*m.span())
            return result
    return None


# --------------------------------------------------------------------------- reference

_URL = re.compile(r"https?://\S+")
_PHOTO = re.compile(rf"(?:{_alt(_forms({'p': vocab.REFERENCES['photo']}))})")
_PREVIOUS = re.compile(rf"(?:{_alt(_forms({'p': vocab.REFERENCES['previous_order']}))})")


def find_reference(message: str, text: _Text) -> Reference | None:
    url = _URL.search(message)
    if url:
        text.cut(*url.span())
        return Reference(kind=ReferenceKind.LINK, detail=url.group(0).rstrip(".,)"))
    for pattern, kind in ((_PREVIOUS, ReferenceKind.PREVIOUS_ORDER), (_PHOTO, ReferenceKind.PHOTO)):
        m = pattern.search(text.s)
        if m:
            text.cut(*m.span())
            return Reference(kind=kind)
    return None


# --------------------------------------------------------------------------- changes

_PART_FORMS = {k: ChangePart(v) for k, v in vocab.all_forms(vocab.PARTS).items()}  # type: ignore[arg-type]
_PART_ALT = _alt(list(_PART_FORMS))


def _template_regex(template: str) -> re.Pattern[str]:
    out = []
    for piece in re.split(r"(\{part\}|\{amount\})", template.lower()):
        if piece == "{part}":
            out.append(rf"(?P<part>{_PART_ALT})")
        elif piece == "{amount}":
            out.append(rf"(?P<amount>{_AMOUNT})")
        else:
            out.append(r"\s+".join(re.escape(w) for w in piece.split(" ")))
    return re.compile(r"(?<!\w)" + "".join(out) + r"(?!\w)")


# Longest templates first so "take in {part} by {amount}" wins over shorter overlapping ones.
_CHANGE_PATTERNS: list[tuple[ChangeAction, re.Pattern[str]]] = sorted(
    ((action, _template_regex(t)) for action, by_lang in vocab.CHANGES.items()
     for forms in by_lang.values() for t in forms),
    key=lambda item: -len(item[1].pattern),
)


def find_changes(text: _Text) -> list[Change]:
    changes: list[Change] = []
    seen: set[tuple[str, str]] = set()
    for action, pattern in _CHANGE_PATTERNS:
        for m in pattern.finditer(text.s):
            groups = m.groupdict()
            part = _PART_FORMS[groups["part"]] if groups.get("part") else ChangePart.WHOLE
            if action in (ChangeAction.SHORTEN, ChangeAction.LENGTHEN) and part is ChangePart.WHOLE:
                part = ChangePart.LENGTH
            key = (action.value, part.value)
            if key in seen:
                continue
            amount = unit = None
            if groups.get("amount"):
                num = re.match(_NUM, groups["amount"])
                amount = parse_number(num.group(0)) if num else None
                unit = _unit_of(groups["amount"]) or "in"
            seen.add(key)
            changes.append(Change(action=action, part=part, amount=amount, unit=unit if amount else None))
            text.cut(*m.span())
    return changes


# --------------------------------------------------------------------------- measurements

_MEAS_FORMS = {k: MeasurementName(v) for k, v in vocab.all_forms(vocab.MEASUREMENTS).items()}  # type: ignore[arg-type]
_LABEL = rf"(?P<label>{_alt(list(_MEAS_FORMS))})"
_VALUE = rf"(?P<num>{_NUM})(?P<unit>\s?{_UNIT})?"
_LABEL_FIRST = re.compile(rf"(?<!\w){_LABEL}\s*[:=\-]?\s*{_VALUE}(?![\w/])")
_NUMBER_FIRST = re.compile(rf"(?<![\w.]){_VALUE}\s*{_LABEL}(?!\w)")


def find_measurements(text: _Text) -> list[Measurement]:
    label_first = list(_LABEL_FIRST.finditer(text.s))
    number_first = list(_NUMBER_FIRST.finditer(text.s))
    # Whichever orientation starts earlier in the message is taken as the customer's style.
    orders = [label_first, number_first]
    if number_first and (not label_first or number_first[0].start() < label_first[0].start()):
        orders.reverse()
    found: dict[MeasurementName, tuple[float, Unit | None]] = {}
    taken: list[tuple[int, int]] = []
    for matches in orders:
        for m in matches:
            if any(s < m.end() and m.start() < e for s, e in taken):
                continue
            name = _MEAS_FORMS[m.group("label")]
            if name in found:
                continue
            try:
                value = parse_number(m.group("num"))
            except ValueError:
                continue
            if not 0 < value < 300:
                continue
            found[name] = (value, _unit_of(m.group("unit")))
            taken.append(m.span())
    units = {u for _, u in found.values() if u}
    default: Unit = "cm" if units == {"cm"} else "in"
    return [Measurement(name=n, value=v, unit=u or default) for n, (v, u) in found.items()]


# --------------------------------------------------------------------------- garment, quantity

_GARMENT_FORMS = {k: Garment(v) for k, v in vocab.all_forms(vocab.GARMENTS).items()}  # type: ignore[arg-type]
_GARMENT = re.compile(rf"(?<!\w)(?P<g>{_alt(list(_GARMENT_FORMS))})(?:e?s)?(?!\w)")


def find_garment(text: _Text) -> tuple[Garment, int]:
    """Garment named first in the message, and its quantity."""
    m = _GARMENT.search(text.s)
    if not m:
        return Garment.OTHER, 1
    garment = _GARMENT_FORMS[m.group("g")]
    before = text.s[max(0, m.start() - 10):m.start()]
    after = text.s[m.end():m.end() + 6]
    qty = 1
    q = re.search(r"(?<![\d.])(\d{1,2})\s*(?:pcs|pieces|nos)?\s*$", before) or re.match(r"\s*x\s?(\d{1,2})\b", after)
    if q and 1 < int(q.group(1)) <= 10:
        qty = int(q.group(1))
    text.cut(*m.span())
    return garment, qty


@dataclass
class RuleBasedParser:
    """Regex + vocabulary parser. Always returns a valid ``Order`` (garment "other" when unsure)."""

    name: str = "rules"

    def parse(self, message: str, message_date: date) -> Order:
        text = _Text(message)
        reference = find_reference(message, text)
        deadline = find_deadline(text, message_date)
        changes = find_changes(text)
        measurements = find_measurements(text)
        garment, quantity = find_garment(text)
        return Order(garment=garment, quantity=quantity, measurements=measurements, changes=changes,
                     deadline=deadline, reference=reference)
