"""Train one of the three Phase-1 Transformers.

    python -m phase1_transformers.training.train --variant encoder_only
    python -m phase1_transformers.training.train --variant decoder_only
    python -m phase1_transformers.training.train --variant encoder_decoder
    python -m phase1_transformers.training.train --variant all [--smoke]

``--smoke`` runs 1 epoch on 64 examples (a pipeline check, NOT an experiment).
Outputs (results/phase1/<variant>/): model.pt, history.json, sanity_checks.json,
and results/figures/phase1_<variant>_loss.png. All numbers come from the run.
"""
from __future__ import annotations

import argparse
import math
import time

import torch
import torch.nn.functional as F

from common.config import load_config, resolve
from common.utils import device_info, get_logger, save_json, set_seed
from phase1_transformers.data import (TOPICS, ClassificationDataset, LMDataset, Seq2SeqDataset,
                                      clean_heading, load_paragraphs, make_loader)
from phase1_transformers.models.decoder_only import DecoderLM
from phase1_transformers.models.encoder_decoder import Seq2SeqTransformer
from phase1_transformers.models.encoder_only import EncoderClassifier
from phase1_transformers.tokenization import BOS, EOS, PAD, WordTokenizer

log = get_logger("phase1", "phase1_train.log")


def build_model(variant: str, vocab: int, mcfg: dict) -> torch.nn.Module:
    common = dict(d_model=mcfg["d_model"], n_heads=mcfg["n_heads"], n_layers=mcfg["n_layers"],
                  d_ff=mcfg["d_ff"], dropout=mcfg["dropout"], max_seq_len=mcfg["max_seq_len"])
    if variant == "encoder_only":
        return EncoderClassifier(vocab, len(TOPICS), **common)
    if variant == "decoder_only":
        return DecoderLM(vocab, **common)
    return Seq2SeqTransformer(vocab, max_tgt_len=mcfg["max_tgt_len"], **common)


def batch_loss(variant: str, model, batch) -> tuple[torch.Tensor, int, int]:
    """Return (loss, n_correct, n_items) - correctness only for the classifier."""
    if variant == "encoder_only":
        x, y = batch
        logits = model(x)
        return F.cross_entropy(logits, y), int((logits.argmax(-1) == y).sum()), len(y)
    if variant == "decoder_only":
        return model.loss(batch), 0, batch.size(0)
    src, tgt = batch
    return model.loss(src, tgt), 0, src.size(0)


@torch.no_grad()
def evaluate(variant: str, model, loader) -> dict:
    model.eval()
    tot, n, correct, items = 0.0, 0, 0, 0
    for b in loader:
        loss, c, k = batch_loss(variant, model, b)
        tot += loss.item() * k
        n += k
        correct += c
        items += k
    out = {"loss": tot / max(n, 1)}
    if variant == "encoder_only":
        out["accuracy"] = correct / max(items, 1)
    if variant == "decoder_only":
        out["perplexity"] = math.exp(min(out["loss"], 20))
    return out


def train_variant(variant: str, smoke: bool = False) -> dict:
    cfg = load_config("phase1")
    vcfg, mcfg = cfg[variant], cfg[variant]["model"]
    set_seed(cfg["seed"])
    train_rows, val_rows = load_paragraphs(str(resolve(cfg["data"]["chunks_path"])), cfg["seed"],
                                           cfg["data"]["val_fraction"])
    if smoke:
        train_rows, val_rows = train_rows[:64], val_rows[:32]
    # Tokenizer is fit on the TRAINING split only (no validation leakage).
    tok_texts = [r["text"] for r in train_rows] + [clean_heading(r["section"]) for r in train_rows]
    tok = WordTokenizer.train(tok_texts, cfg["data"]["vocab_size"], cfg["data"]["min_freq"])
    out_dir = resolve("results/phase1") / (variant + ("_smoke" if smoke else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    tok.save(out_dir / "tokenizer.json")

    L = mcfg["max_seq_len"]
    if variant == "encoder_only":
        tr, va = ClassificationDataset(train_rows, tok, L), ClassificationDataset(val_rows, tok, L)
    elif variant == "decoder_only":
        tr, va = LMDataset(train_rows, tok, L), LMDataset(val_rows, tok, L)
    else:
        tr, va = (Seq2SeqDataset(train_rows, tok, L, mcfg["max_tgt_len"]),
                  Seq2SeqDataset(val_rows, tok, L, mcfg["max_tgt_len"]))
    tl = make_loader(tr, vcfg["batch_size"], True, cfg["seed"])
    vl = make_loader(va, vcfg["batch_size"], False, cfg["seed"])

    model = build_model(variant, len(tok), mcfg)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=vcfg["lr"], weight_decay=vcfg["weight_decay"])
    epochs = 1 if smoke else vcfg["epochs"]
    total_steps = epochs * len(tl)
    warm = max(1, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))
    log.info("[%s] train=%d val=%d vocab=%d params=%d steps=%d", variant, len(tr), len(va), len(tok), n_params, total_steps)

    hist = {"epoch": [], "train_loss": [], "val_loss": [], "step_loss": [], "val_metrics": []}
    t0 = time.time()
    step = 0
    for ep in range(1, epochs + 1):
        model.train()
        run, k = 0.0, 0
        for b in tl:
            loss, _, n = batch_loss(variant, model, b)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run += loss.item() * n
            k += n
            hist["step_loss"].append([step, loss.item()])
        vm = evaluate(variant, model, vl)
        hist["epoch"].append(ep)
        hist["train_loss"].append(run / k)
        hist["val_loss"].append(vm["loss"])
        hist["val_metrics"].append(vm)
        log.info("[%s] epoch %d train_loss=%.4f val=%s", variant, ep, run / k, {a: round(b, 4) for a, b in vm.items()})
    duration = time.time() - t0
    torch.save({"state_dict": model.state_dict(), "config": mcfg, "vocab": len(tok)}, out_dir / "model.pt")

    sanity = sanity_checks(variant, model, tok, va, mcfg)
    summary = {
        "variant": variant, "smoke_test": smoke, "task": vcfg["task"], "model_config": mcfg,
        "dataset": {"source": f"paragraphs from the {len({r['paper_id'] for r in train_rows})} indexed research PDFs (reference lists removed)",
                    "train_examples": len(tr), "val_examples": len(va), "vocab_size": len(tok)},
        "objective": {"encoder_only": "cross-entropy over 5 topic classes (<cls> pooling)",
                      "decoder_only": "next-token cross-entropy (causal LM)",
                      "encoder_decoder": "token cross-entropy with teacher forcing"}[variant],
        "optimizer": "AdamW", "lr": vcfg["lr"], "weight_decay": vcfg["weight_decay"],
        "batch_size": vcfg["batch_size"], "epochs": epochs, "steps": step,
        "parameters": n_params, "train_seconds": round(duration, 1),
        "final_train_loss": hist["train_loss"][-1], "final_val": hist["val_metrics"][-1],
        "best_val_loss": min(hist["val_loss"]), "hardware": device_info(),
    }
    save_json(hist, out_dir / "history.json")
    save_json(sanity, out_dir / "sanity_checks.json")
    save_json(summary, out_dir / "summary.json")
    if not smoke:
        plot_history(variant, hist)
    return summary


@torch.no_grad()
def sanity_checks(variant: str, model, tok: WordTokenizer, val_ds, mcfg: dict, n: int = 5) -> list[dict]:
    """Qualitative input/output pairs on *validation* examples (never seen in training)."""
    model.eval()
    out = []
    if variant == "encoder_only":
        picked, seen = [], set()
        for i in range(len(val_ds)):                     # one validation example per class
            if val_ds[i][1] not in seen:
                seen.add(val_ds[i][1])
                picked.append(i)
        for i in picked[:n]:
            x, y = val_ds[i]
            probs = torch.softmax(model(torch.tensor([x])), -1)[0]
            out.append({"input": tok.decode(x)[:240], "gold": TOPICS[y], "pred": TOPICS[int(probs.argmax())],
                        "confidence": round(float(probs.max()), 3)})
    elif variant == "decoder_only":
        torch.manual_seed(0)
        for prompt in ["the risc-v vector extension", "placement is", "formal verification of the processor",
                       "the accelerator uses a systolic array", "reinforcement learning"]:
            ids = torch.tensor([[BOS] + tok.encode(prompt)])
            gen = model.generate(ids, max_new_tokens=25, temperature=0.8, top_k=20, eos_id=EOS)
            out.append({"prompt": prompt, "generated": tok.decode(gen[0].tolist())})
    else:
        for i in range(min(n, len(val_ds))):
            src, tgt = val_ds[i]
            pred = model.greedy_decode(torch.tensor([src]), BOS, EOS, mcfg["max_tgt_len"])[0].tolist()
            out.append({"input": tok.decode(src)[:240], "reference_heading": tok.decode(tgt),
                        "generated_heading": tok.decode(pred)})
    return out


def plot_history(variant: str, hist: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=200)
    ax.plot(hist["epoch"], hist["train_loss"], marker="o", ms=3, label="train", color="#1f5fa8")
    ax.plot(hist["epoch"], hist["val_loss"], marker="s", ms=3, label="validation", color="#d1495b")
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title(variant.replace("_", "-"), fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = resolve("results/figures") / f"phase1_{variant}_loss.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="all", choices=["all", "encoder_only", "decoder_only", "encoder_decoder"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    variants = ["encoder_only", "decoder_only", "encoder_decoder"] if a.variant == "all" else [a.variant]
    for v in variants:
        train_variant(v, a.smoke)
    if not a.smoke:  # merge whatever full runs exist into one summary file
        from common.utils import load_json
        merged = {}
        for v in ("encoder_only", "decoder_only", "encoder_decoder"):
            p = resolve("results/phase1") / v / "summary.json"
            if p.exists():
                merged[v] = load_json(p)
        save_json(merged, "results/metrics/phase1_summary.json")


if __name__ == "__main__":
    main()
