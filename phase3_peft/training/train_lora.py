"""LoRA fine-tuning of Qwen2.5-0.5B-Instruct on the grounded-citation dataset.

    python -m phase3_peft.training.train_lora            # full run (config: configs/peft.yaml)
    python -m phase3_peft.training.train_lora --smoke    # 4 optimizer steps, pipeline check only

LoRA (Hu et al., 2021): for a frozen weight W in R^{d x k}, learn
    W' = W + (alpha / r) * B A,   B in R^{d x r}, A in R^{r x k}, r << min(d, k)
B is initialised to zero, so training starts exactly at the base model.
Only A and B of the target projections are trained.

Loss is computed on the assistant (answer) tokens only; prompt and context
tokens are masked with -100. On a CUDA GPU with bitsandbytes installed, set
training.mode=qlora_4bit_gpu (or use the Colab notebook) to load the base model
in 4-bit NF4 (QLoRA, Dettmers et al., 2023).
"""
from __future__ import annotations

import argparse
import math
import random
import time

import torch

from common.config import load_config, resolve
from common.utils import device_info, get_logger, load_jsonl, save_json, set_seed

log = get_logger("lora", "lora_train.log")


def tokenize_example(tok, messages: list[dict], max_len: int) -> dict | None:
    """Chat-template the example; labels = -100 everywhere except the answer."""
    prompt_ids = list(tok.apply_chat_template(messages[:-1], add_generation_prompt=True, tokenize=True, return_dict=False))
    full_ids = list(tok.apply_chat_template(messages, tokenize=True, return_dict=False))
    # Qwen's template ends the assistant turn with "<|im_end|>\n"; the trailing newline is not supervised.
    while full_ids and full_ids[-1] != tok.convert_tokens_to_ids("<|im_end|>"):
        full_ids.pop()
    if full_ids[: len(prompt_ids)] != prompt_ids or len(full_ids) > max_len:
        return None
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "labels": labels}


def load_model(pcfg: dict, mode: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(pcfg["base_model"])
    if mode == "qlora_4bit_gpu":
        from transformers import BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training

        q = pcfg["qlora"]
        bnb = BitsAndBytesConfig(load_in_4bit=q["load_in_4bit"], bnb_4bit_quant_type=q["bnb_4bit_quant_type"],
                                 bnb_4bit_compute_dtype=getattr(torch, q["bnb_4bit_compute_dtype"]),
                                 bnb_4bit_use_double_quant=q["bnb_4bit_use_double_quant"])
        model = AutoModelForCausalLM.from_pretrained(pcfg["base_model"], quantization_config=bnb, device_map="auto")
        model = prepare_model_for_kbit_training(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(pcfg["base_model"], dtype=torch.float32)
    return tok, model


def main() -> None:
    from peft import LoraConfig, get_peft_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--mode", default=None, help="override training.mode")
    a = ap.parse_args()
    pcfg = load_config("peft")
    tcfg, lcfg = pcfg["training"], pcfg["lora"]
    mode = a.mode or tcfg["mode"]
    set_seed(pcfg["seed"])
    tok, model = load_model(pcfg, mode)
    device = next(model.parameters()).device if mode == "qlora_4bit_gpu" else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device) if mode != "qlora_4bit_gpu" else None
    lora = LoraConfig(r=lcfg["r"], lora_alpha=lcfg["alpha"], lora_dropout=lcfg["dropout"],
                      target_modules=lcfg["target_modules"], bias=lcfg["bias"], task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log.info("trainable params %d / %d (%.4f%%)", trainable, total, 100 * trainable / total)

    train_raw, val_raw = load_jsonl(pcfg["dataset"]["train_path"]), load_jsonl(pcfg["dataset"]["val_path"])
    enc = lambda rows: [x for x in (tokenize_example(tok, r["messages"], tcfg["max_seq_len"]) for r in rows) if x]
    train, val = enc(train_raw), enc(val_raw)
    dropped = (len(train_raw) - len(train), len(val_raw) - len(val))
    if not train:
        raise RuntimeError("no training examples survived tokenisation - check max_seq_len and the chat template")
    if a.smoke:
        train, val = train[:32], val[:8]
    rng = random.Random(pcfg["seed"])
    accum = tcfg["gradient_accumulation_steps"]
    epochs = 1 if a.smoke else tcfg["epochs"]
    steps_per_epoch = math.ceil(len(train) / (accum * tcfg["per_device_batch_size"]))
    total_steps = 4 if a.smoke else steps_per_epoch * epochs
    warm = max(1, int(tcfg["warmup_ratio"] * total_steps))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=tcfg["learning_rate"], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))

    @torch.no_grad()
    def val_loss() -> float:
        model.eval()
        tot, n = 0.0, 0
        for ex in val:
            ids = torch.tensor([ex["input_ids"]], device=device)
            lab = torch.tensor([ex["labels"]], device=device)
            tot += model(input_ids=ids, labels=lab).loss.item()
            n += 1
        model.train()
        return tot / max(n, 1)

    hist = {"step": [], "train_loss": [], "lr": [], "eval_step": [], "val_loss": []}
    v0 = val_loss()
    hist["eval_step"].append(0)
    hist["val_loss"].append(v0)
    log.info("step 0 val_loss=%.4f (base model, adapter initialised to zero)", v0)
    model.train()
    t0, step, micro, run = time.time(), 0, 0, []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ep in range(epochs):
        order = list(range(len(train)))
        rng.shuffle(order)
        for i in order:
            ex = train[i]
            ids = torch.tensor([ex["input_ids"]], device=device)
            lab = torch.tensor([ex["labels"]], device=device)
            loss = model(input_ids=ids, labels=lab).loss / accum
            loss.backward()
            run.append(loss.item() * accum)
            micro += 1
            if micro % accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                hist["step"].append(step)
                hist["train_loss"].append(sum(run) / len(run))
                hist["lr"].append(sched.get_last_lr()[0])
                run = []
                if step % tcfg["logging_steps"] == 0:
                    log.info("step %d/%d loss=%.4f lr=%.2e elapsed=%.0fs", step, total_steps, hist["train_loss"][-1],
                             hist["lr"][-1], time.time() - t0)
                if step % tcfg["eval_every_steps"] == 0 or step == total_steps:
                    v = val_loss()
                    hist["eval_step"].append(step)
                    hist["val_loss"].append(v)
                    log.info("step %d val_loss=%.4f", step, v)
                if step >= total_steps:
                    break
        if step >= total_steps:
            break
    duration = time.time() - t0
    out = resolve(tcfg["output_dir"] + ("_smoke" if a.smoke else ""))
    model.save_pretrained(str(out))
    tok.save_pretrained(str(out))
    summary = {
        "smoke_test": a.smoke, "base_model": pcfg["base_model"], "method": "QLoRA (4-bit NF4)" if mode == "qlora_4bit_gpu" else "LoRA (fp32, CPU)",
        "lora_r": lcfg["r"], "lora_alpha": lcfg["alpha"], "lora_dropout": lcfg["dropout"], "target_modules": lcfg["target_modules"],
        "quantization": pcfg["qlora"] if mode == "qlora_4bit_gpu" else None,
        "learning_rate": tcfg["learning_rate"], "batch_size": tcfg["per_device_batch_size"],
        "gradient_accumulation_steps": accum, "effective_batch_size": accum * tcfg["per_device_batch_size"],
        "epochs": epochs, "max_seq_len": tcfg["max_seq_len"], "optimizer_steps": step,
        "train_examples": len(train), "val_examples": len(val), "dropped_over_length": dropped,
        "trainable_params": trainable, "total_params": total, "trainable_pct": 100 * trainable / total,
        "train_seconds": round(duration, 1), "initial_val_loss": hist["val_loss"][0], "final_val_loss": hist["val_loss"][-1],
        "final_train_loss": hist["train_loss"][-1] if hist["train_loss"] else None,
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None,
        "hardware": device_info(), "adapter_dir": str(out.relative_to(resolve('.'))),
    }
    save_json(hist, out / "training_history.json")
    save_json(summary, out / "training_summary.json")
    if not a.smoke:
        save_json(summary, "results/metrics/lora_training_summary.json")
        plot(hist)
    log.info("done: %s", summary)


def plot(hist: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=200)
    ax.plot(hist["step"], hist["train_loss"], lw=1, color="#1f5fa8", label="train (per optimizer step)")
    ax.plot(hist["eval_step"], hist["val_loss"], marker="s", ms=4, color="#d1495b", label="validation")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("answer-token cross-entropy")
    ax.set_title("LoRA fine-tuning (Qwen2.5-0.5B-Instruct)", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(resolve("results/figures/phase3_lora_loss.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
