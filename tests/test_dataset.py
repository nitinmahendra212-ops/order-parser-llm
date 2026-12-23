import json

import pytest

from orderparser.dataset import (
    build_dataset,
    dedup,
    normalize_message,
    read_jsonl,
    stratified_split,
    write_jsonl,
)


def test_normalize_ignores_case_emoji_and_spacing() -> None:
    assert normalize_message("Hi  Bhaiya, Blouse 34 🙏") == normalize_message("hi bhaiya blouse 34")
    assert normalize_message("waist 30") != normalize_message("waist 31")
    assert "pin.it/abc" in normalize_message("see https://pin.it/abc")


def test_dedup_keeps_first_and_respects_exclude() -> None:
    recs = [{"id": 1, "message": "Kurta 38"}, {"id": 2, "message": "kurta  38!"}, {"id": 3, "message": "blouse 34"}]
    assert [r["id"] for r in dedup(recs)] == [1, 3]
    assert [r["id"] for r in dedup(recs, exclude=["BLOUSE 34"])] == [1]


def test_stratified_split_sizes_and_coverage() -> None:
    recs = [{"id": i, "message": str(i), "lang_mix": mix} for i, mix in enumerate(["en"] * 100 + ["hi+te"] * 40)]
    splits = stratified_split(recs, 0.1, 0.2, seed=1)
    assert {k: len(v) for k, v in splits.items()} == {"train": 98, "val": 14, "test": 28}
    ids = [r["id"] for s in splits.values() for r in s]
    assert sorted(ids) == list(range(140))
    for split in splits.values():
        assert {r["lang_mix"] for r in split} == {"en", "hi+te"}
    assert stratified_split(recs, 0.1, 0.2, seed=1) == splits


@pytest.mark.parametrize("val, test", [(-0.1, 0.1), (0.5, 0.5), (1.0, 0.0)])
def test_stratified_split_rejects_bad_fractions(val, test) -> None:
    with pytest.raises(ValueError):
        stratified_split([], val, test)


def test_jsonl_round_trip(tmp_path) -> None:
    recs = [{"message": "ravika 34 కావాలి"}, {"message": "x"}]
    assert write_jsonl(tmp_path / "a" / "x.jsonl", recs) == 2
    assert read_jsonl(tmp_path / "a" / "x.jsonl") == recs


def test_build_dataset_writes_disjoint_splits(tmp_path) -> None:
    hand = tmp_path / "handwritten"
    out = tmp_path / "synthetic"
    from orderparser.generate import generate_examples

    leaked = generate_examples(5, seed=3)[0].message
    write_jsonl(hand / "test.jsonl", [{"message": leaked}])
    stats = build_dataset(300, out, seed=3, val_frac=0.1, test_frac=0.1, exclude_dir=hand)
    assert stats.generated == 300 and stats.kept <= 299
    splits = {s: read_jsonl(out / f"{s}.jsonl") for s in ("train", "val", "test")}
    assert sum(len(v) for v in splits.values()) == stats.kept
    keys = [normalize_message(r["message"]) for v in splits.values() for r in v]
    assert len(keys) == len(set(keys))
    assert normalize_message(leaked) not in keys
    saved = json.loads((out / "stats.json").read_text())
    assert saved["sizes"] == {s: len(v) for s, v in splits.items()}
