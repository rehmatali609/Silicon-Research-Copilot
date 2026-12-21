"""Evaluate trained Phase-1 models on their validation splits + attention/mask figure.

    python -m phase1_transformers.training.evaluate
Writes results/metrics/phase1_eval.json and results/figures/phase1_attention_masks.png
"""
from __future__ import annotations

import math

import numpy as np
import torch

from common.config import load_config, resolve
from common.utils import save_json, set_seed
from phase1_transformers.data import (TOPICS, ClassificationDataset, LMDataset, Seq2SeqDataset, load_paragraphs,
                                      make_loader)
from phase1_transformers.models.masks import causal_mask, padding_mask
from phase1_transformers.tokenization import BOS, EOS, WordTokenizer
from phase1_transformers.training.train import build_model, evaluate


def load(variant: str):
    d = resolve("results/phase1") / variant
    ck = torch.load(d / "model.pt", map_location="cpu")
    tok = WordTokenizer.load(d / "tokenizer.json")
    m = build_model(variant, ck["vocab"], ck["config"])
    m.load_state_dict(ck["state_dict"])
    return m.eval(), tok, ck["config"]


def main() -> None:
    cfg = load_config("phase1")
    set_seed(cfg["seed"])
    _, val_rows = load_paragraphs(str(resolve(cfg["data"]["chunks_path"])), cfg["seed"], cfg["data"]["val_fraction"])
    out = {}
    # encoder-only: accuracy, macro-F1, confusion matrix, majority baseline
    m, tok, mc = load("encoder_only")
    ds = ClassificationDataset(val_rows, tok, mc["max_seq_len"])
    preds, gold = [], []
    with torch.no_grad():
        for x, y in make_loader(ds, 64, False, 0):
            preds += m(x).argmax(-1).tolist()
            gold += y.tolist()
    cm = np.zeros((len(TOPICS), len(TOPICS)), int)
    for g, p in zip(gold, preds):
        cm[g, p] += 1
    f1s = []
    for c in range(len(TOPICS)):
        tp, fp, fn = cm[c, c], cm[:, c].sum() - cm[c, c], cm[c, :].sum() - cm[c, c]
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    out["encoder_only"] = {"val_examples": len(gold), "accuracy": float(np.mean(np.array(preds) == np.array(gold))),
                           "macro_f1": float(np.mean(f1s)), "per_class_f1": dict(zip(TOPICS, map(float, f1s))),
                           "majority_class_baseline": float(np.bincount(gold).max() / len(gold)),
                           "confusion_matrix": {"labels": TOPICS, "matrix": cm.tolist()}}
    # decoder-only: perplexity
    m, tok, mc = load("decoder_only")
    r = evaluate("decoder_only", m, make_loader(LMDataset(val_rows, tok, mc["max_seq_len"]), 32, False, 0))
    out["decoder_only"] = {"val_loss": r["loss"], "val_perplexity": r["perplexity"], "vocab_size": len(tok),
                           "uniform_baseline_perplexity": len(tok)}
    # encoder-decoder: exact match + token F1 of generated headings
    m, tok, mc = load("encoder_decoder")
    ds = Seq2SeqDataset(val_rows, tok, mc["max_seq_len"], mc["max_tgt_len"])
    em, f1 = [], []
    with torch.no_grad():
        for i in range(len(ds)):
            src, tgt = ds[i]
            pred = m.greedy_decode(torch.tensor([src]), BOS, EOS, mc["max_tgt_len"])[0].tolist()
            p, g = tok.decode(pred).split(), tok.decode(tgt).split()
            em.append(float(p == g))
            common = sum(min(p.count(w), g.count(w)) for w in set(p))
            f1.append(0.0 if not common else 2 * common / (len(p) + len(g)))
    out["encoder_decoder"] = {"val_examples": len(ds), "exact_match": float(np.mean(em)), "token_f1": float(np.mean(f1))}
    save_json(out, "results/metrics/phase1_eval.json")
    print(out)
    attention_figure()


def attention_figure() -> None:
    """Show padding mask, causal mask and real attention weights of the trained decoder."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m, tok, _ = load("decoder_only")
    text = "the row stationary dataflow minimizes data movement energy"
    ids = torch.tensor([[BOS] + tok.encode(text)])
    with torch.no_grad():
        m(ids)
    att = m.blocks[0].self_attn.last_attn[0].mean(0).numpy()       # layer 1, averaged over heads
    labels = ["<bos>"] + [tok.itos[i] for i in ids[0, 1:].tolist()]
    padded = torch.tensor([[5, 6, 7, 8, 0, 0]])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    axes[0].imshow(padding_mask(padded)[0, 0].expand(6, 6).numpy(), cmap="Blues", vmin=0, vmax=1)
    axes[0].set_title("Padding mask (2 pad keys)", fontsize=8)
    axes[1].imshow(causal_mask(6)[0, 0].numpy(), cmap="Blues", vmin=0, vmax=1)
    axes[1].set_title("Causal mask (lower-triangular)", fontsize=8)
    axes[2].imshow(att, cmap="viridis")
    axes[2].set_xticks(range(len(labels)), labels, rotation=90, fontsize=5)
    axes[2].set_yticks(range(len(labels)), labels, fontsize=5)
    axes[2].set_title("Trained decoder attention (layer 1)", fontsize=8)
    for a in axes[:2]:
        a.set_xlabel("key position")
        a.set_ylabel("query position")
    fig.tight_layout()
    fig.savefig(resolve("results/figures/phase1_attention_masks.png"), dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
