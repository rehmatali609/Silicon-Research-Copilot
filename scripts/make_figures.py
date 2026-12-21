"""Regenerate every figure from the result files (no numbers are typed in by hand).

    python -m scripts.make_figures
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common.config import resolve
from common.utils import load_json

FIG = resolve("results/figures")
BLUE, RED, GREEN, GREY, ORANGE = "#1f5fa8", "#d1495b", "#2e8b57", "#6c757d", "#e8a33d"
CFG_COL = {"C1": GREY, "C2": BLUE, "C3": RED}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=220)
    plt.close(fig)
    print("wrote", FIG / name)


def architecture():
    from common.config import load_config
    rc = load_config("rag")
    cs, ov = rc["chunking"]["chunk_size_chars"], rc["chunking"]["overlap_chars"]
    thr, k, mode = rc["retrieval"]["similarity_threshold"], rc["retrieval"]["top_k"], rc["retrieval"]["mode"]
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#eef3fb", ec=BLUE, fs=7, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else None, wrap=True)

    def arrow(x1, y1, x2, y2, c="#333", style="-|>", ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=9, color=c, lw=0.9, linestyle=ls))

    # offline indexing lane
    ax.text(1, 59, "Offline indexing (Phase 2)", fontsize=7.5, weight="bold", color=BLUE)
    lane = [("16 full-text PDFs\n(+ abstract-only\nsupport)", 1), ("PDF ingestion\nPyMuPDF, cleaning,\nsection & page", 17),
            (f"Section-aware\nchunking\n{cs} / {ov} chars", 33), ("Embeddings\nbge-small-en-v1.5\n(384-d)", 49),
            ("FAISS IndexFlatIP\n+ BM25 index\n+ metadata", 65)]
    for t, x in lane:
        box(x, 44, 14, 12, t)
    for (_, x1), (_, x2) in zip(lane, lane[1:]):
        arrow(x1 + 14.5, 50, x2 - 0.5, 50)
    # online lane
    ax.text(1, 38, "Online question answering (integrated Copilot)", fontsize=7.5, weight="bold", color=RED)
    box(1, 22, 12, 12, "User query\n(CLI / Streamlit)", fc="#fdeef0", ec=RED)
    box(16, 22, 13, 12, "Out-of-domain\ngate (domain\nprototypes)", fc="#fdeef0", ec=RED)
    box(32, 22, 14, 12, f"{mode.capitalize()} retrieval\ntop-{k}, cosine\nthreshold {thr}", fc="#fdeef0", ec=RED)
    box(49, 22, 14, 12, "Context builder\n+ citation prompt\n[chunk_id] format", fc="#fdeef0", ec=RED)
    box(66, 22, 15, 12, "Qwen2.5-0.5B-Instruct\n(frozen)  +  LoRA\nadapter (Phase 3)", fc="#fff6e6", ec=ORANGE)
    box(84, 22, 15, 12, "Citation validator\n+ claim verifier\n-> [P#, Sec, p.N]", fc="#fdeef0", ec=RED)
    for x1, x2 in ((13.5, 15.5), (29.5, 31.5), (46.5, 48.5), (63.5, 65.5), (81.5, 83.5)):
        arrow(x1, 28, x2, 28)
    arrow(66, 43.5, 41, 34.5, c=BLUE)  # index feeds retrieval
    # fallbacks
    box(16, 6, 30, 9, "Refusal / 'Insufficient evidence' fallback\n(gate, similarity threshold or model abstains)", fc="#f4f4f4", ec=GREY, fs=6.5)
    arrow(22, 21.5, 22, 15.5, c=GREY, ls="--")
    arrow(39, 21.5, 39, 15.5, c=GREY, ls="--")
    box(52, 6, 22, 9, "Answer + evidence +\nlatency / log record", fc="#eaf6ee", ec=GREEN, fs=6.5)
    arrow(91, 21.5, 66, 15.5, c=GREEN)
    arrow(74.5, 10.5, 76.5, 10.5, c=GREEN)
    box(77, 6, 22, 9, "Evaluation: Recall@k, MRR,\ncitation precision, NLI\nfaithfulness, ROUGE-L", fc="#eaf6ee", ec=GREEN, fs=6.3)
    # phase 1 / phase 3 notes
    box(83, 44, 16, 12, "Phase 1 (offline):\nEnc / Dec / Enc-Dec\nfrom scratch on the\nsame corpus", fc="#f4f4f4", ec=GREY, fs=6.2)
    box(64, 37.5, 19, 4.5, "Phase 3: LoRA adapter trained on\ncited-answer instruction data", fc="#fff6e6", ec=ORANGE, fs=5.6)
    arrow(73.5, 37, 73.5, 34.5, c=ORANGE)
    save(fig, "architecture.png")


def phase1():
    s = resolve("results/metrics/phase1_summary.json")
    if not s.exists():
        return
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    for ax, v in zip(axes, ("encoder_only", "decoder_only", "encoder_decoder")):
        p = resolve(f"results/phase1/{v}/history.json")
        if not p.exists():
            ax.set_title(f"{v}: not run")
            continue
        h = load_json(p)
        ax.plot(h["epoch"], h["train_loss"], color=BLUE, marker="o", ms=2, label="train")
        ax.plot(h["epoch"], h["val_loss"], color=RED, marker="s", ms=2, label="validation")
        ax.set_title({"encoder_only": "Encoder-only (topic cls.)", "decoder_only": "Decoder-only (causal LM)",
                      "encoder_decoder": "Enc-Dec (heading gen.)"}[v], fontsize=8)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("cross-entropy")
    axes[0].legend(fontsize=7)
    save(fig, "phase1_loss_curves.png")


def retrieval():
    p = resolve("results/metrics/retrieval_ablation.csv")
    if not p.exists():
        return
    d = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    modes = ["dense", "bm25", "hybrid"]
    sizes = sorted(d.chunk_size.unique())
    w = 0.26
    for i, m in enumerate(modes):
        dd = d[d["mode"] == m].set_index("chunk_size").reindex(sizes)
        axes[0].bar([j + (i - 1) * w for j in range(len(sizes))], dd["hit@5"], w, label=m, color=[GREY, ORANGE, BLUE][i])
    axes[0].set_xticks(range(len(sizes)), [f"{s} chars" for s in sizes])
    axes[0].set_ylabel("chunk Hit@5")
    axes[0].set_ylim(0, 1)
    axes[0].legend(fontsize=7, ncol=3)
    axes[0].set_title("Chunk size x retrieval mode", fontsize=8)
    from common.config import load_config
    cs = load_config("rag")["chunking"]["chunk_size_chars"]
    for m, c in zip(modes, [GREY, ORANGE, BLUE]):
        r = d[(d["mode"] == m) & (d.chunk_size == cs)].iloc[0]
        ks = [1, 3, 5, 10]
        axes[1].plot(ks, [r[f"hit@{k}"] for k in ks], marker="o", color=c, label=f"{m} (chunk)")
        axes[1].plot(ks, [r[f"paper_recall@{k}"] for k in ks], ls="--", color=c, alpha=0.7, label=f"{m} (paper)")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Hit@k / paper recall@k")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title(f"Recall vs k (chunk size {cs})", fontsize=8)
    axes[1].legend(fontsize=6, ncol=2)
    save(fig, "retrieval_ablation.png")


def thresholds():
    p = resolve("results/metrics/retrieval_per_question.csv")
    if not p.exists():
        return
    d = pd.read_csv(p)
    from common.config import load_config
    thr = load_config("rag")["retrieval"]["similarity_threshold"]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    cats = ["single", "comparison", "insufficient", "out_of_domain"]
    for i, c in enumerate(cats):
        v = d[d.category == c]["max_dense"]
        ax.scatter([i] * len(v), v, s=12, alpha=0.7, color=[BLUE, GREEN, ORANGE, RED][i])
    ax.axhline(thr, color="k", ls="--", lw=0.8)
    ax.text(3.45, thr + 0.005, f"threshold {thr}", fontsize=6, ha="right")
    ax.set_xticks(range(4), ["single", "compare", "insuff.", "OOD"])
    ax.set_ylabel("max dense cosine (top-1)")
    ax.set_title("Evidence-gate separability", fontsize=8)
    save(fig, "threshold_separation.png")


def benchmark():
    p = resolve("results/metrics/benchmark_scores.json")
    if not p.exists():
        return
    s = [r for r in load_json(p) if "status" not in r]
    if not s:
        return
    metrics = [("answer_rate_answerable", "Answer rate (answerable)"), ("key_fact_recall", "Key-fact recall"), ("rougeL_f", "ROUGE-L F1"), ("gold_support", "Gold-evidence support"),
               ("faithfulness", "Context faithfulness"), ("format_compliance", "Citation format"),
               ("citation_gold_paper_precision", "Citation paper prec."),
               ("insufficient_abstention_rate", "Insufficient abstention"), ("ood_refusal_rate", "OOD refusal")]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    w = 0.8 / len(s)
    for i, r in enumerate(s):
        vals = [r.get(m) if r.get(m) is not None else 0 for m, _ in metrics]
        bars = ax.bar([j + (i - (len(s) - 1) / 2) * w for j in range(len(metrics))], vals, w, color=CFG_COL[r["config"]],
                      label=f"{r['config']}: {r['name']}")
        for j, (m, _) in enumerate(metrics):
            if r.get(m) is None:
                ax.text(j + (i - (len(s) - 1) / 2) * w, 0.02, "n/a", ha="center", fontsize=5, rotation=90)
    ax.set_xticks(range(len(metrics)), [l for _, l in metrics], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score (0-1)")
    ax.legend(fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    ax.grid(axis="y", alpha=0.3)
    save(fig, "benchmark_comparison.png")
    pq = resolve("results/metrics/benchmark_per_question.csv")
    if pq.exists():
        d = pd.read_csv(pq)
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        data = [d[d.config == c]["latency_s"].dropna() for c in ("C1", "C2", "C3") if c in set(d.config)]
        labels = [c for c in ("C1", "C2", "C3") if c in set(d.config)]
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.5)
        for patch, c in zip(bp["boxes"], labels):
            patch.set_facecolor(CFG_COL[c])
            patch.set_alpha(0.6)
        ax.set_ylabel("end-to-end latency (s, CPU)")
        ax.set_title("Response latency per configuration", fontsize=8)
        save(fig, "latency.png")


def lora():
    p = resolve("results/phase3/adapter/training_history.json")
    if not p.exists():
        return
    h = load_json(p)
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.plot(h["step"], h["train_loss"], color=BLUE, lw=1, label="train")
    ax.plot(h["eval_step"], h["val_loss"], color=RED, marker="s", ms=3, label="validation")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("answer-token CE")
    ax.set_title("LoRA fine-tuning loss", fontsize=8)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    save(fig, "phase3_lora_loss.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (architecture, phase1, retrieval, thresholds, benchmark, lora):
        f()
