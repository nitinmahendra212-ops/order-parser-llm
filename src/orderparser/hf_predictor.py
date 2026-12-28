"""Predictors for a Hugging Face base model and for a base model with a LoRA adapter.

torch, transformers and peft are imported inside the loaders, so the rest of the package (and the
tests) work without them. Decoding is greedy, which keeps evaluation deterministic.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterator
from datetime import date
from typing import Any

from orderparser.predictors import Prediction
from orderparser.prompt import build_messages, render


@contextlib.contextmanager
def _inference_mode() -> Iterator[None]:
    try:
        import torch
    except ImportError:
        yield
        return
    with torch.inference_mode():
        yield


def _compute_dtype() -> Any:
    """bf16 where the GPU supports it (A100, L4), else fp16 (T4)."""
    import torch

    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16


def _quant_config(load_in_4bit: bool) -> Any:
    if not load_in_4bit:
        return None
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=_compute_dtype())


def _load_base(model_id: str, load_in_4bit: bool) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", torch_dtype="auto",
                                                 quantization_config=_quant_config(load_in_4bit))
    model.eval()
    return model, tokenizer


class HFPredictor:
    """Greedy generation with the shared prompt. ``model`` and ``tokenizer`` are HF objects."""

    def __init__(self, model: Any, tokenizer: Any, name: str = "hf", max_new_tokens: int = 320) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.name = name
        self.max_new_tokens = max_new_tokens

    @classmethod
    def from_pretrained(cls, model_id: str, load_in_4bit: bool = False, **kwargs: Any) -> HFPredictor:
        model, tokenizer = _load_base(model_id, load_in_4bit)
        return cls(model, tokenizer, name=f"base:{model_id}", **kwargs)

    @classmethod
    def from_adapter(cls, adapter: str, base_model: str | None = None, load_in_4bit: bool = False,
                     merge: bool = False, **kwargs: Any) -> HFPredictor:
        """Load a LoRA adapter on top of its base model (read from the adapter config if not given)."""
        from peft import PeftConfig, PeftModel

        base_id = base_model or PeftConfig.from_pretrained(adapter).base_model_name_or_path
        model, tokenizer = _load_base(base_id, load_in_4bit)
        model = PeftModel.from_pretrained(model, adapter)
        if merge and not load_in_4bit:
            model = model.merge_and_unload()  # faster generation; not possible on 4-bit weights
        model.eval()
        return cls(model, tokenizer, name=f"finetuned:{adapter}", **kwargs)

    def prompt(self, message: str, message_date: date) -> str:
        return render(build_messages(message, message_date), self.tokenizer)

    def predict(self, message: str, message_date: date) -> Prediction:
        start = time.perf_counter()
        inputs = self.tokenizer(self.prompt(message, message_date), return_tensors="pt", add_special_tokens=False)
        inputs = inputs.to(self.model.device)
        n_in = inputs["input_ids"].shape[-1]
        with _inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tokenizer.pad_token_id)
        new_tokens = out[0][n_in:]
        raw = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return Prediction(raw.strip(), (time.perf_counter() - start) * 1000, prompt_tokens=int(n_in),
                          completion_tokens=len(new_tokens))
