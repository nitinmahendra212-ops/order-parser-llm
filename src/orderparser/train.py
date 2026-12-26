"""LoRA / QLoRA supervised fine-tuning with transformers + peft + trl.

The config and dataset preparation are plain Python so they can be tested without torch. The
training step imports torch, transformers, peft and trl only when it runs.

Examples use TRL's conversational prompt-completion format: the prompt is the shared system and
user messages from ``prompt.build_messages`` and the completion is the compact JSON target, so the
loss is computed on the JSON only.
"""

from __future__ import annotations

import inspect
import json
from dataclasses import asdict, dataclass, field, fields
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from orderparser.prompt import ChatMessage, build_messages, target_text
from orderparser.schema import Order


@dataclass
class LoraSettings:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] | str = "all-linear"


@dataclass
class TrainConfig:
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    train_file: str = "data/synthetic/train.jsonl"
    val_file: str | None = "data/synthetic/val.jsonl"
    output_dir: str = "outputs/qlora"
    load_in_4bit: bool = True
    lora: LoraSettings = field(default_factory=LoraSettings)
    epochs: float = 1.0
    max_steps: int = -1
    learning_rate: float = 2e-4
    batch_size: int = 8
    grad_accum: int = 2
    max_length: int = 768
    warmup_ratio: float = 0.03
    lr_scheduler: str = "cosine"
    logging_steps: int = 20
    eval_steps: int = 200
    save_steps: int = 200
    max_train_samples: int | None = None
    max_val_samples: int | None = 500
    seed: int = 42
    bf16: bool = True
    gradient_checkpointing: bool = True
    report_to: str = "none"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        data = dict(data)
        if isinstance(data.get("lora"), dict):
            data["lora"] = LoraSettings(**data["lora"])
        return cls(**data)

    @classmethod
    def from_yaml(cls, path: Path, overrides: dict[str, Any] | None = None) -> TrainConfig:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        data.update(overrides or {})
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_overrides(pairs: list[str]) -> dict[str, Any]:
    """``key=value`` strings from the command line, values parsed as YAML (so 1e-4, true, null work)."""
    out: dict[str, Any] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise ValueError(f"expected key=value, got {pair!r}")
        out[key.strip()] = yaml.safe_load(value)
    return out


def sft_example(record: dict[str, Any]) -> dict[str, list[ChatMessage]]:
    order = Order.model_validate(record["order"])
    prompt = build_messages(record["message"], date.fromisoformat(record["message_date"]))
    return {"prompt": prompt, "completion": [{"role": "assistant", "content": target_text(order)}]}


def load_sft_records(path: Path, limit: int | None = None) -> list[dict[str, list[ChatMessage]]]:
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            out.append(sft_example(json.loads(line)))
            if limit is not None and len(out) >= limit:
                break
    return out


def lora_kwargs(cfg: TrainConfig) -> dict[str, Any]:
    return {"r": cfg.lora.r, "lora_alpha": cfg.lora.alpha, "lora_dropout": cfg.lora.dropout,
            "target_modules": cfg.lora.target_modules, "bias": "none", "task_type": "CAUSAL_LM"}


def sft_kwargs(cfg: TrainConfig, has_eval: bool) -> dict[str, Any]:
    kw: dict[str, Any] = {
        "output_dir": cfg.output_dir, "num_train_epochs": cfg.epochs, "max_steps": cfg.max_steps,
        "learning_rate": cfg.learning_rate, "per_device_train_batch_size": cfg.batch_size,
        "per_device_eval_batch_size": cfg.batch_size, "gradient_accumulation_steps": cfg.grad_accum,
        "warmup_ratio": cfg.warmup_ratio, "lr_scheduler_type": cfg.lr_scheduler,
        "logging_steps": cfg.logging_steps, "save_steps": cfg.save_steps, "save_total_limit": 2,
        "seed": cfg.seed, "bf16": cfg.bf16, "gradient_checkpointing": cfg.gradient_checkpointing,
        "report_to": cfg.report_to, "max_length": cfg.max_length, "completion_only_loss": True,
    }
    if has_eval:
        kw.update(eval_strategy="steps", eval_steps=cfg.eval_steps)
    return kw


def filter_kwargs(cls: type, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keep only arguments ``cls`` accepts; TRL renames options between releases."""
    params = inspect.signature(cls).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    if "max_length" in kwargs and "max_length" not in params and "max_seq_length" in params:
        kwargs = {**kwargs, "max_seq_length": kwargs["max_length"]}
    return {k: v for k, v in kwargs.items() if k in params}


def train(cfg: TrainConfig) -> Path:
    """Fine-tune and save the adapter and tokenizer to ``cfg.output_dir/adapter``."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant = None
    if cfg.load_in_4bit:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.bfloat16 if cfg.bf16 else torch.float16)
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, quantization_config=quant, device_map="auto",
                                                 torch_dtype=torch.bfloat16 if cfg.bf16 else torch.float16)
    if cfg.load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.gradient_checkpointing)

    train_ds = Dataset.from_list(load_sft_records(Path(cfg.train_file), cfg.max_train_samples))
    eval_ds = None
    if cfg.val_file and Path(cfg.val_file).exists():
        eval_ds = Dataset.from_list(load_sft_records(Path(cfg.val_file), cfg.max_val_samples))

    args = SFTConfig(**filter_kwargs(SFTConfig, sft_kwargs(cfg, eval_ds is not None)))
    trainer_kw: dict[str, Any] = {"model": model, "args": args, "train_dataset": train_ds, "eval_dataset": eval_ds,
                                  "peft_config": LoraConfig(**lora_kwargs(cfg))}
    trainer_kw["processing_class" if "processing_class" in inspect.signature(SFTTrainer).parameters
               else "tokenizer"] = tokenizer
    trainer = SFTTrainer(**trainer_kw)
    trainer.train()

    out = Path(cfg.output_dir) / "adapter"
    trainer.save_model(str(out))
    tokenizer.save_pretrained(str(out))
    (out / "train_config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    log = [row for row in trainer.state.log_history if "loss" in row or "eval_loss" in row]
    (out / "log_history.json").write_text(json.dumps(log, indent=2))
    return out
