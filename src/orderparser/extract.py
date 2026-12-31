"""Pull a JSON object out of raw model output and repair common mistakes.

Small models wrap JSON in code fences or chatter, use single quotes or Python literals, leave
trailing commas, or get cut off at the token limit. ``extract_json`` handles these and reports
whether repair was needed, so evaluation can count strict validity separately.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from orderparser.schema import Order, validate_order

_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)(?:```|$)", re.S)
_ENUM_KEYS = {"garment", "name", "action", "part", "kind", "unit"}
_MAX_SPANS = 10  # later ``{`` positions to try before giving up


@dataclass
class Extraction:
    data: dict[str, Any] | None
    strict: bool  # parsed as-is, no repair needed
    repairs: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.data is not None


def _find_object(text: str, start: int = 0) -> tuple[str, bool]:
    """Return the first top-level ``{...}`` span at or after ``start`` and whether it was closed."""
    start = text.find("{", start)
    if start < 0:
        return "", False
    depth = 0
    in_str: str | None = None
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == in_str:
                in_str = None
        elif ch in "\"'":
            in_str = ch
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return text[start:i + 1], True
    return text[start:], False


def _close_truncated(text: str) -> str:
    """Close an unterminated string and any open brackets, dropping a dangling key or comma."""
    stack: list[str] = []
    in_str = False
    escape = False
    for ch in text:
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    if in_str:
        text += '"'
    text = text.rstrip()
    # Drop a trailing incomplete member: `, "key"`, `, "key":`, `"key": ` or a trailing comma.
    text = re.sub(r',?\s*"[^"]*"\s*:\s*$', "", text)
    text = re.sub(r',\s*"[^"]*"$', "", text) if stack and stack[-1] == "}" else text
    text = re.sub(r",\s*$", "", text)
    return text + "".join(reversed(stack))


def _swap_quotes(text: str) -> str:
    """Turn single-quoted strings into double-quoted ones, leaving apostrophes inside "..." alone."""
    out: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == '"':
            j = i + 1
            while j < len(text) and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1])
            i = j + 1
        elif ch == "'":
            j = i + 1
            buf = []
            while j < len(text) and text[j] != "'":
                if text[j] == "\\" and j + 1 < len(text):
                    buf.append(text[j + 1])
                    j += 2
                    continue
                buf.append(text[j])
                j += 1
            out.append(json.dumps("".join(buf), ensure_ascii=False))
            i = j + 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


_STR_OR_COMMENT = re.compile(r'"(?:\\.|[^"\\])*"|[ \t]*//[^\n]*')


def _strip_comments(text: str) -> str:
    return _STR_OR_COMMENT.sub(lambda m: m.group(0) if m.group(0).startswith('"') else "", text)


_SMART_QUOTES = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'"})

_REPAIRS: list[tuple[str, Any]] = [
    ("smart_quotes", lambda s: s.translate(_SMART_QUOTES)),
    ("single_quotes", _swap_quotes),
    ("comments", _strip_comments),
    ("python_literals", lambda s: re.sub(r"(?<![\"\w])(True|False|None)(?![\"\w])",
                                         lambda m: {"True": "true", "False": "false", "None": "null"}[m.group(1)], s)),
    ("unquoted_keys", lambda s: re.sub(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)", r'\1"\2"\3', s)),
    ("trailing_commas", lambda s: re.sub(r",(\s*[}\]])", r"\1", s)),
]


def _repair(candidate: str, closed: bool) -> tuple[dict[str, Any] | None, list[str], str | None]:
    fixed = candidate
    repairs: list[str] = []
    for name, fn in _REPAIRS:
        new = fn(fixed)
        if new != fixed:
            repairs.append(name)
            fixed = new
    if not closed:
        fixed = _close_truncated(fixed)
        repairs.append("truncated")
    try:
        data = json.loads(fixed)
    except json.JSONDecodeError as exc:
        return None, repairs, f"invalid JSON after repair: {exc.msg}"
    if not isinstance(data, dict):
        return None, repairs, "top-level JSON is not an object"
    return data, repairs, None


def extract_json(raw: str) -> Extraction:
    """Find and parse the first JSON object in ``raw``, repairing it if needed.

    If the first ``{...}`` span cannot be repaired (e.g. a brace in chatter before the answer),
    later spans are tried; the error from the first one is kept if none parse.
    """
    text = raw.strip()
    prefix: list[str] = []
    fence = _FENCE.search(text)
    if fence and "{" in fence.group(1):
        text = fence.group(1)
        prefix.append("code_fence")
    pos = text.find("{")
    if pos < 0:
        return Extraction(None, False, prefix, "no JSON object found")

    first: Extraction | None = None
    for _ in range(_MAX_SPANS):
        if pos < 0:
            break
        candidate, closed = _find_object(text, pos)
        repairs = list(prefix)
        if candidate != raw.strip() and "code_fence" not in repairs:
            repairs.append("surrounding_text")
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return Extraction(data, not repairs, repairs)
        except json.JSONDecodeError:
            pass
        data, fixes, error = _repair(candidate, closed)
        if data is not None:
            return Extraction(data, False, repairs + fixes)
        first = first or Extraction(None, False, repairs + fixes, error)
        pos = text.find("{", pos + 1)
    assert first is not None
    return first


def _clean(value: Any, key: str | None = None) -> Any:
    """Drop nulls and normalise enum-like strings ("Blouse " -> "blouse", "sleeve length" -> "sleeve_length")."""
    if isinstance(value, dict):
        return {k: _clean(v, k) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_clean(v) for v in value if v is not None]
    if isinstance(value, str) and key in _ENUM_KEYS:
        return re.sub(r"[\s-]+", "_", value.strip().lower())
    return value


@dataclass
class ParseResult:
    order: Order | None
    extraction: Extraction
    error: str | None = None

    @property
    def json_valid(self) -> bool:
        return self.extraction.ok

    @property
    def schema_valid(self) -> bool:
        return self.order is not None


def parse_order(raw: str) -> ParseResult:
    """Raw model output -> validated ``Order`` (or the reason it failed)."""
    ext = extract_json(raw)
    if ext.data is None:
        return ParseResult(None, ext, ext.error)
    order, err = validate_order(_clean(ext.data))
    return ParseResult(order, ext, err)
