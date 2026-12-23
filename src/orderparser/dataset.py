"""Build train/val/test JSONL splits from synthetic examples."""

from __future__ import annotations

import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from orderparser.generate import GeneratorConfig, generate_examples

SPLITS = ("train", "val", "test")


def normalize_message(text: str) -> str:
    """Key used for dedup: lowercase, no emojis/punctuation, single spaces."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] in "LNZ" or ch in "./:")
    return re.sub(r"\s+", " ", text).strip()


def dedup(records: Iterable[dict[str, Any]], exclude: Iterable[str] = ()) -> list[dict[str, Any]]:
    """Drop records whose normalized message was already seen or is in ``exclude``."""
    seen = {normalize_message(m) for m in exclude}
    out = []
    for rec in records:
        key = normalize_message(rec["message"])
        if key in seen:
            continue
        seen.add(key)
        out.append(rec)
    return out


def stratified_split(records: Sequence[dict[str, Any]], val_frac: float, test_frac: float, seed: int = 0,
                     key: str = "lang_mix") -> dict[str, list[dict[str, Any]]]:
    """Split so every value of ``key`` appears in roughly the same proportions in each split."""
    if not 0 <= val_frac < 1 or not 0 <= test_frac < 1 or val_frac + test_frac >= 1:
        raise ValueError("val_frac and test_frac must be in [0, 1) and sum to less than 1")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        groups[rec[key]].append(rec)
    rng = random.Random(seed)
    out: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLITS}
    for name in sorted(groups):
        group = groups[name][:]
        rng.shuffle(group)
        n_test = round(len(group) * test_frac)
        n_val = round(len(group) * val_frac)
        out["test"] += group[:n_test]
        out["val"] += group[n_test:n_test + n_val]
        out["train"] += group[n_test + n_val:]
    for split in out.values():
        rng.shuffle(split)
    return out


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_handwritten_messages(directory: Path) -> list[str]:
    """Messages from the hand-written set, so synthetic data never leaks into it."""
    if not directory.exists():
        return []
    return [rec["message"] for p in sorted(directory.glob("*.jsonl")) for rec in read_jsonl(p)]


@dataclass
class BuildStats:
    generated: int
    kept: int
    sizes: dict[str, int]
    lang_mix: dict[str, dict[str, int]]

    def to_dict(self) -> dict[str, Any]:
        return {"generated": self.generated, "kept": self.kept, "sizes": self.sizes, "lang_mix": self.lang_mix}


def build_dataset(n: int, out_dir: Path, seed: int = 0, val_frac: float = 0.05, test_frac: float = 0.05,
                  exclude_dir: Path | None = None, cfg: GeneratorConfig | None = None) -> BuildStats:
    records = [e.to_record() for e in generate_examples(n, seed=seed, cfg=cfg)]
    exclude = load_handwritten_messages(exclude_dir) if exclude_dir else []
    kept = dedup(records, exclude=exclude)
    splits = stratified_split(kept, val_frac, test_frac, seed=seed)
    sizes = {name: write_jsonl(out_dir / f"{name}.jsonl", recs) for name, recs in splits.items()}
    mix = {name: dict(sorted(Counter(r["lang_mix"] for r in recs).items())) for name, recs in splits.items()}
    stats = BuildStats(generated=len(records), kept=len(kept), sizes=sizes, lang_mix=mix)
    (out_dir / "stats.json").write_text(json.dumps(stats.to_dict(), indent=2))
    return stats
