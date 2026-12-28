import json
import sys
from pathlib import Path

import pytest

from orderparser.prompt import SYSTEM_PROMPT, training_example
from orderparser.train import (
    TrainConfig,
    filter_kwargs,
    load_sft_records,
    lora_kwargs,
    parse_overrides,
    sft_kwargs,
)

ROOT = Path(__file__).resolve().parents[1]
RECORD = {"message": "2 blouse bust 34", "message_date": "2026-03-02",
          "order": {"garment": "blouse", "quantity": 2, "measurements": [{"name": "bust", "value": 34}]}}


def test_repo_config_loads() -> None:
    cfg = TrainConfig.from_yaml(ROOT / "configs/qlora.yaml")
    assert cfg.load_in_4bit and cfg.lora.r == 16 and cfg.lora.target_modules == "all-linear"
    assert cfg.learning_rate == pytest.approx(2e-4)


def test_overrides_and_unknown_keys(tmp_path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("base_model: tiny\nlora: {r: 4}\n")
    cfg = TrainConfig.from_yaml(path, parse_overrides(["max_steps=10", "bf16=false", "val_file=null"]))
    assert cfg.base_model == "tiny" and cfg.lora.r == 4 and cfg.lora.alpha == 32
    assert cfg.max_steps == 10 and cfg.bf16 is False and cfg.val_file is None
    with pytest.raises(ValueError, match="unknown"):
        TrainConfig.from_dict({"lr": 1})
    with pytest.raises(ValueError):
        parse_overrides(["oops"])


def test_training_example_is_prompt_completion() -> None:
    ex = training_example(RECORD)
    assert [m["role"] for m in ex["prompt"]] == ["system", "user"]
    assert ex["prompt"][0]["content"] == SYSTEM_PROMPT
    assert "2026-03-02 (Monday)" in ex["prompt"][1]["content"]
    target = json.loads(ex["completion"][0]["content"])
    assert target == {"garment": "blouse", "quantity": 2, "measurements": [{"name": "bust", "value": 34.0}]}


def test_load_sft_records_limit(tmp_path) -> None:
    path = tmp_path / "train.jsonl"
    path.write_text("\n".join(json.dumps(RECORD) for _ in range(5)) + "\n\n")
    assert len(load_sft_records(path)) == 5
    assert len(load_sft_records(path, limit=2)) == 2


def test_kwargs_and_filtering() -> None:
    cfg = TrainConfig()
    assert lora_kwargs(cfg)["lora_alpha"] == 32
    kw = sft_kwargs(cfg, has_eval=False)
    assert "eval_strategy" not in kw and sft_kwargs(cfg, has_eval=True)["eval_steps"] == cfg.eval_steps

    class OldConfig:
        def __init__(self, output_dir: str, max_seq_length: int = 512) -> None: ...

    assert filter_kwargs(OldConfig, kw) == {"output_dir": cfg.output_dir, "max_seq_length": cfg.max_length}


def test_import_is_light() -> None:
    assert "trl" not in sys.modules and "torch" not in sys.modules
