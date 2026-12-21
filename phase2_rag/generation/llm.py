"""Thin wrapper around a Hugging Face causal LM (+ optional LoRA adapter)."""
from __future__ import annotations

import time
from pathlib import Path

import torch

from common.config import resolve


class LocalLLM:
    def __init__(self, model_name: str, adapter_path: str | None = None, max_new_tokens: int = 220,
                 repetition_penalty: float = 1.1, device: str | None = None) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        self.adapter_path = None
        if adapter_path:
            ap = resolve(adapter_path)
            if not (Path(ap) / "adapter_config.json").exists():
                raise FileNotFoundError(f"LoRA adapter not found at {ap}. Train it with: python main.py train-lora")
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(ap))
            self.adapter_path = str(ap)
        self.model = model.to(self.device).eval()
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.repetition_penalty = repetition_penalty

    @torch.no_grad()
    def chat(self, messages: list[dict], max_new_tokens: int | None = None) -> tuple[str, dict]:
        enc = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                                 return_dict=True).to(self.device)
        t0 = time.perf_counter()
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens or self.max_new_tokens, do_sample=False,
                                  repetition_penalty=self.repetition_penalty,
                                  pad_token_id=self.tokenizer.eos_token_id)
        new = out[0, enc["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new, skip_special_tokens=True).strip()
        return text, {"prompt_tokens": int(enc["input_ids"].shape[1]), "new_tokens": int(len(new)),
                      "gen_seconds": time.perf_counter() - t0}
