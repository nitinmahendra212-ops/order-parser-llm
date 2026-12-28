"""Synthetic (message, order) pairs.

An order is sampled first and the message is rendered from it, so the label is exact by
construction. Rendering mixes languages fragment by fragment, varies number and unit formats,
shuffles fragment order and adds chat noise (typos, emojis, stretched words, odd casing).
"""

from __future__ import annotations

import random
import re
import string
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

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
from orderparser.vocab import Lang

# Which measurements make sense for which garment family.
_UPPER = [MeasurementName.BUST, MeasurementName.WAIST, MeasurementName.SHOULDER, MeasurementName.LENGTH,
          MeasurementName.SLEEVE_LENGTH, MeasurementName.SLEEVE_ROUND, MeasurementName.ARMHOLE,
          MeasurementName.FRONT_NECK, MeasurementName.BACK_NECK]
_LOWER = [MeasurementName.WAIST, MeasurementName.HIP, MeasurementName.LENGTH, MeasurementName.INSEAM,
          MeasurementName.THIGH]
_FULL = [MeasurementName.BUST, MeasurementName.WAIST, MeasurementName.HIP, MeasurementName.SHOULDER,
         MeasurementName.LENGTH, MeasurementName.SLEEVE_LENGTH, MeasurementName.ARMHOLE, MeasurementName.FRONT_NECK]
_SHIRT = [MeasurementName.BUST, MeasurementName.WAIST, MeasurementName.SHOULDER, MeasurementName.LENGTH,
          MeasurementName.SLEEVE_LENGTH, MeasurementName.NECK_ROUND]

MEASUREMENTS_BY_GARMENT: dict[Garment, list[MeasurementName]] = {
    Garment.BLOUSE: _UPPER,
    Garment.KURTA: _FULL,
    Garment.ANARKALI: _FULL,
    Garment.DRESS: _FULL,
    Garment.SALWAR: _LOWER,
    Garment.CHURIDAR: _LOWER,
    Garment.TROUSERS: _LOWER,
    Garment.PETTICOAT: [MeasurementName.WAIST, MeasurementName.LENGTH],
    Garment.LEHENGA: [MeasurementName.WAIST, MeasurementName.HIP, MeasurementName.LENGTH],
    Garment.SHIRT: _SHIRT,
    Garment.SHERWANI: _SHIRT,
    Garment.SAREE_FALL: [],
}

# Typical ranges in inches; cm values are derived.
_RANGES: dict[MeasurementName, tuple[float, float]] = {
    MeasurementName.BUST: (28, 48), MeasurementName.WAIST: (24, 44), MeasurementName.HIP: (32, 52),
    MeasurementName.SHOULDER: (12, 18), MeasurementName.LENGTH: (14, 56), MeasurementName.SLEEVE_LENGTH: (16, 24),
    MeasurementName.SLEEVE_ROUND: (9, 16), MeasurementName.ARMHOLE: (14, 22), MeasurementName.FRONT_NECK: (5, 10),
    MeasurementName.BACK_NECK: (6, 12), MeasurementName.NECK_ROUND: (13, 18), MeasurementName.INSEAM: (26, 34),
    MeasurementName.THIGH: (18, 28),
}

_LOWER_GARMENTS = {Garment.SALWAR, Garment.CHURIDAR, Garment.TROUSERS, Garment.PETTICOAT, Garment.LEHENGA}

# Garment-specific overrides for length and sleeve length (inches).
_LENGTH_RANGES: dict[Garment, tuple[float, float]] = {
    Garment.BLOUSE: (13, 17), Garment.KURTA: (36, 46), Garment.ANARKALI: (44, 56), Garment.DRESS: (34, 56),
    Garment.SALWAR: (36, 42), Garment.CHURIDAR: (38, 44), Garment.TROUSERS: (36, 44), Garment.PETTICOAT: (36, 42),
    Garment.LEHENGA: (38, 44), Garment.SHIRT: (26, 32), Garment.SHERWANI: (38, 46),
}
_SLEEVE_RANGES: dict[Garment, tuple[float, float]] = {Garment.BLOUSE: (4, 12)}

_EXCLUSIVE = [{ChangeAction.ADD_SLEEVES, ChangeAction.REMOVE_SLEEVES}]

_DEADLINE_OFFSETS = [0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 7, 10, 14, 20]
_AMOUNTS = [0.5, 0.5, 1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 3.0]
_SIZED_ACTIONS = {ChangeAction.TAKE_IN, ChangeAction.LET_OUT, ChangeAction.SHORTEN, ChangeAction.LENGTHEN}
_PART_ACTIONS = _SIZED_ACTIONS | {ChangeAction.REPAIR}
_PARTS_FOR_SIZE = [ChangePart.SLEEVE, ChangePart.WAIST, ChangePart.BUST, ChangePart.HIP, ChangePart.SHOULDER,
                   ChangePart.WHOLE]
_PARTS_FOR_REPAIR = [ChangePart.ZIP, ChangePart.NECK, ChangePart.SLEEVE]
_LENGTH_ACTIONS = {ChangeAction.SHORTEN, ChangeAction.LENGTHEN}


@dataclass(frozen=True)
class GeneratorConfig:
    p_deadline: float = 0.7
    p_reference: float = 0.4
    p_cm: float = 0.15
    p_code_mix: float = 0.35
    p_greeting: float = 0.6
    p_filler: float = 0.5
    p_emoji: float = 0.4
    p_typo: float = 0.03
    p_multi_quantity: float = 0.08
    lang_weights: tuple[float, float, float] = (0.3, 0.35, 0.35)  # en, hi, te


DEFAULT_CONFIG = GeneratorConfig()


@dataclass
class Example:
    id: str
    message: str
    message_date: date
    order: Order
    langs: list[Lang] = field(default_factory=list)

    @property
    def lang_mix(self) -> str:
        """Primary language first, then any others, e.g. 'hi', 'te+en'."""
        primary, *rest = self.langs
        return "+".join([primary, *sorted(set(rest) - {primary})])

    def to_record(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "message": self.message,
            "message_date": self.message_date.isoformat(),
            "lang_mix": self.lang_mix,
            "order": self.order.to_json_dict(),
        }


# --------------------------------------------------------------------------- order sampling


def _round_value(value: float, unit: str, rng: random.Random) -> float:
    if unit == "cm":
        return float(round(value * 2.54))
    return round(value * 2) / 2 if rng.random() < 0.3 else float(round(value))


def sample_order(rng: random.Random, message_date: date, cfg: GeneratorConfig | None = None) -> Order:
    cfg = cfg or DEFAULT_CONFIG
    garment = rng.choice([g for g in Garment if g is not Garment.OTHER])
    names = MEASUREMENTS_BY_GARMENT[garment]
    unit: Unit = "cm" if rng.random() < cfg.p_cm else "in"

    mode = rng.choices(["new", "alter", "both"], weights=[0.5, 0.35, 0.15])[0] if names else "none"
    measurements: list[Measurement] = []
    if mode in ("new", "both"):
        for name in rng.sample(names, k=rng.randint(min(2, len(names)), min(6, len(names)))):
            lo, hi = _value_range(garment, name)
            measurements.append(Measurement(name=name, value=_round_value(rng.uniform(lo, hi), unit, rng), unit=unit))

    changes: list[Change] = []
    if mode in ("alter", "both"):
        actions = _sample_actions(garment, rng)
        # A sleeve add/remove makes any other sleeve change meaningless.
        sleeve_actions = {ChangeAction.ADD_SLEEVES, ChangeAction.REMOVE_SLEEVES}
        used_parts: set[ChangePart] = {ChangePart.SLEEVE} if sleeve_actions & set(actions) else set()
        for action in actions:
            change = _sample_change(action, garment, unit, used_parts, rng)
            if change is not None:
                changes.append(change)
                used_parts.add(ChangePart(change.part))
        if not changes:
            changes.append(Change(action=ChangeAction.ADD_LINING))

    deadline = None
    if rng.random() < cfg.p_deadline:
        deadline = message_date + timedelta(days=rng.choice(_DEADLINE_OFFSETS))

    reference = None
    if rng.random() < cfg.p_reference:
        kind = rng.choice(list(ReferenceKind))
        detail = _random_url(rng) if kind is ReferenceKind.LINK else None
        reference = Reference(kind=kind, detail=detail)

    quantity = rng.randint(2, 4) if rng.random() < cfg.p_multi_quantity else 1
    return Order(garment=garment, quantity=quantity, measurements=measurements, changes=changes,
                 deadline=deadline, reference=reference)


def _value_range(garment: Garment, name: MeasurementName) -> tuple[float, float]:
    if name is MeasurementName.LENGTH:
        return _LENGTH_RANGES.get(garment, _RANGES[name])
    if name is MeasurementName.SLEEVE_LENGTH:
        return _SLEEVE_RANGES.get(garment, _RANGES[name])
    return _RANGES[name]


def _sample_actions(garment: Garment, rng: random.Random) -> list[ChangeAction]:
    if garment in _LOWER_GARMENTS:
        pool = [*_SIZED_ACTIONS, ChangeAction.ADD_LINING, ChangeAction.REPAIR]
    else:
        pool = list(ChangeAction)
    actions = rng.sample(pool, k=rng.randint(1, 3))
    for group in _EXCLUSIVE:
        clash = [a for a in actions if a in group]
        for extra in clash[1:]:
            actions.remove(extra)
    return actions


def _sample_change(action: ChangeAction, garment: Garment, unit: Unit, used: set[ChangePart],
                   rng: random.Random) -> Change | None:
    lower = garment in _LOWER_GARMENTS
    if action in _SIZED_ACTIONS:
        if action in _LENGTH_ACTIONS:
            pool = [ChangePart.LENGTH] if lower else [ChangePart.SLEEVE, ChangePart.LENGTH]
        else:
            pool = [ChangePart.WAIST, ChangePart.HIP, ChangePart.WHOLE] if lower else _PARTS_FOR_SIZE
        pool = [p for p in pool if p not in used]
        if not pool:
            return None
        part = rng.choice(pool)
        if rng.random() < 0.75:
            amount = rng.choice(_AMOUNTS)
            if unit == "cm":
                amount = float(max(1, round(amount * 2.54)))
            return Change(action=action, part=part, amount=amount, unit=unit)
        return Change(action=action, part=part)
    if action is ChangeAction.REPAIR:
        pool = [p for p in ([ChangePart.ZIP] if lower else _PARTS_FOR_REPAIR) if p not in used]
        return Change(action=action, part=rng.choice(pool)) if pool else None
    return Change(action=action)


def _random_url(rng: random.Random) -> str:
    token = "".join(rng.choices(string.ascii_letters + string.digits, k=rng.randint(6, 10)))
    host = rng.choice(["https://pin.it/", "https://www.instagram.com/p/", "https://in.pinterest.com/pin/"])
    return host + token


# --------------------------------------------------------------------------- rendering


def _fmt_number(value: float, rng: random.Random) -> str:
    whole, frac = int(value), value - int(value)
    if abs(frac - 0.5) < 1e-9:
        return rng.choice([f"{whole}.5", f"{whole} 1/2", f"{whole}½"]) if whole else rng.choice(["0.5", "half", "1/2"])
    return str(whole)


def _fmt_measurement(label: str, value: float, unit: str, rng: random.Random) -> str:
    num = _fmt_number(value, rng) + rng.choice(vocab.MEASUREMENT_UNITS[unit])
    return rng.choice([f"{label} {num}", f"{label}-{num}", f"{label}:{num}", f"{label} = {num}", f"{num} {label}"])


def _fmt_amount(amount: float, unit: str, rng: random.Random) -> str:
    num = _fmt_number(amount, rng)
    if num in ("half", "1/2", "0.5") and unit == "in":
        return rng.choice(["half inch", "1/2 inch", "0.5 inch", "aadha inch"])
    word = {"in": rng.choice(["inch", "in", "inches", '"']), "cm": rng.choice(["cm", "cms"])}[unit]
    return f"{num} {word}" if word != '"' else f'{num}"'


def _ordinal(day: int) -> str:
    if 11 <= day % 100 <= 13:
        return f"{day}th"
    return f"{day}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(day % 10, 'th') }"


def _fmt_deadline(deadline: date, message_date: date, lang: Lang, rng: random.Random) -> str:
    offset = (deadline - message_date).days
    options: list[str] = []
    if offset in vocab.RELATIVE_DAYS and offset != 7:
        options += vocab.RELATIVE_DAYS[offset][lang]
    if 1 <= offset <= 7 and offset not in (0,):
        # "friday" means the next friday strictly after the message date.
        options += vocab.WEEKDAYS[deadline.weekday()][lang]
    month = rng.choice(vocab.MONTHS[deadline.month - 1])
    explicit = [f"{_ordinal(deadline.day)} {month}", f"{month} {deadline.day}", f"{deadline.day}/{deadline.month}",
                f"{deadline.day} {month}"]
    if lang == "hi":
        explicit.append(f"{deadline.day} tarikh")
    elif lang == "te":
        explicit.append(f"{deadline.day} tariku")
    options += explicit
    phrase = rng.choice(options)
    return rng.choice(vocab.DEADLINE_TEMPLATES[lang]).format(d=phrase)


class _LangPicker:
    def __init__(self, rng: random.Random, cfg: GeneratorConfig) -> None:
        self.rng = rng
        self.cfg = cfg
        self.primary: Lang = rng.choices(vocab.LANGS, weights=cfg.lang_weights)[0]
        self.used: list[Lang] = [self.primary]

    def __call__(self) -> Lang:
        lang = self.primary
        if self.rng.random() < self.cfg.p_code_mix:
            lang = self.rng.choice([x for x in vocab.LANGS if x != self.primary])
        self.used.append(lang)
        return lang


def render_message(order: Order, message_date: date, rng: random.Random,
                   cfg: GeneratorConfig | None = None) -> tuple[str, list[Lang]]:
    cfg = cfg or DEFAULT_CONFIG
    pick = _LangPicker(rng, cfg)
    garment = Garment(order.garment)

    lang = pick()
    g_text = rng.choice(vocab.GARMENTS[garment][lang])
    if order.quantity > 1:
        g_text = rng.choice([f"{order.quantity} {g_text}", f"{g_text} x{order.quantity}", f"{order.quantity} pcs {g_text}"])
    opener = rng.choice(vocab.ORDER_OPENERS[lang]).format(g=g_text)

    body: list[str] = []
    if order.measurements:
        lang = pick()
        parts = [_fmt_measurement(rng.choice(vocab.MEASUREMENTS[MeasurementName(m.name)][lang]), m.value, m.unit, rng)
                 for m in order.measurements]
        body.append(rng.choice([", ", " ", "\n", " / "]).join(parts))
    for ch in order.changes:
        lang = pick()
        body.append(_fmt_change(ch, lang, rng))
    tail: list[str] = []
    if order.deadline is not None:
        tail.append(_fmt_deadline(order.deadline, message_date, pick(), rng))
    if order.reference is not None:
        lang = pick()
        template = rng.choice(vocab.REFERENCES[str(order.reference.kind)][lang])
        tail.append(template.format(url=order.reference.detail or ""))

    rng.shuffle(body)
    rng.shuffle(tail)
    fragments = [opener, *body, *tail]
    if rng.random() < 0.25 and len(fragments) > 2:
        # Some people lead with the deadline or measurements.
        fragments.insert(0, fragments.pop(rng.randrange(1, len(fragments))))
    if rng.random() < cfg.p_greeting:
        fragments.insert(0, rng.choice(vocab.GREETINGS[pick.primary]))
    if rng.random() < cfg.p_filler:
        fragments.append(rng.choice(vocab.FILLERS[pick.primary]))

    sep = rng.choice([", ", ". ", " ", "\n", " .. "])
    text = sep.join(fragments)
    text = _add_noise(text, rng, cfg)
    return text, pick.used


def _fmt_change(ch: Change, lang: Lang, rng: random.Random) -> str:
    action = ChangeAction(ch.action)
    templates = vocab.CHANGES[action][lang]
    if ch.amount is not None:
        templates = [t for t in templates if "{amount}" in t] or templates
    else:
        templates = [t for t in templates if "{amount}" not in t] or templates
    part_text = rng.choice(vocab.PARTS[ChangePart(ch.part)][lang]) if action in _PART_ACTIONS else ""
    amount_text = _fmt_amount(ch.amount, ch.unit or "in", rng) if ch.amount is not None else ""
    return re.sub(r"\s+", " ", rng.choice(templates).format(part=part_text, amount=amount_text)).strip()


_PROTECTED = re.compile(r"https?://\S+|\d")


def _typo(word: str, rng: random.Random) -> str:
    i = rng.randrange(len(word) - 1)
    kind = rng.random()
    if kind < 0.4:
        return word[:i] + word[i + 1:]  # drop
    if kind < 0.8:
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]  # swap
    return word[:i] + word[i] + word[i:]  # double


def _add_noise(text: str, rng: random.Random, cfg: GeneratorConfig) -> str:
    def maybe_typo(match: re.Match[str]) -> str:
        word = match.group(0)
        if len(word) > 3 and word.isascii() and rng.random() < cfg.p_typo:
            return _typo(word, rng)
        return word

    pieces = []
    last = 0
    for m in _PROTECTED.finditer(text):
        pieces.append(re.sub(r"[A-Za-z]+", maybe_typo, text[last:m.start()]))
        pieces.append(m.group(0))
        last = m.end()
    pieces.append(re.sub(r"[A-Za-z]+", maybe_typo, text[last:]))
    text = "".join(pieces)

    if rng.random() < 0.15:
        text = re.sub(r"\b(please|pls|plz|jaldi|urgent)\b", lambda m: m.group(0) + m.group(0)[-1] * rng.randint(2, 4), text)
    roll = rng.random()
    if roll < 0.1:
        text = text.upper() if not re.search(r"https?://", text) else text
    elif roll < 0.6:
        text = text.lower() if not re.search(r"https?://", text) else text
    if rng.random() < cfg.p_emoji:
        text += " " + "".join(rng.choices(vocab.EMOJIS, k=rng.randint(1, 3)))
    return text


def generate_examples(n: int, seed: int = 0, start: date = date(2026, 1, 1), days: int = 365,
                      cfg: GeneratorConfig | None = None) -> list[Example]:
    """Generate ``n`` examples with message dates spread over ``days`` days from ``start``."""
    cfg = cfg or DEFAULT_CONFIG
    rng = random.Random(seed)
    examples = []
    for i in range(n):
        message_date = start + timedelta(days=rng.randrange(days))
        order = sample_order(rng, message_date, cfg)
        message, langs = render_message(order, message_date, rng, cfg)
        examples.append(Example(id=f"syn-{seed}-{i:06d}", message=message, message_date=message_date,
                                order=order, langs=langs))
    return examples
