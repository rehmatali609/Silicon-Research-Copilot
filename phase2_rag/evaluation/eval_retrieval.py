"""Retrieval evaluation + ablation over chunk size, retrieval mode and top-k.

    python -m phase2_rag.evaluation.eval_retrieval            # default index only
    python -m phase2_rag.evaluation.eval_retrieval --ablation # + chunk-size ablation (re-chunks & re-embeds)

Writes results/metrics/retrieval_*.json|csv and results/figures/retrieval_*.png
"""
from __future__ import annotations

import argparse
import copy

import numpy as np
import pandas as pd

from common.config import load_config, resolve
from common.utils import get_logger, load_jsonl, save_json
from phase2_rag.build_index import build_index
from phase2_rag.embeddings.embedder import Embedder
from phase2_rag.evaluation import metrics as M
from phase2_rag.evaluation.benchmark import load_benchmark, resolve_gold
from phase2_rag.ingestion.ingest import build_chunks
from phase2_rag.retrieval.retriever import Retriever
from phase2_rag.retrieval.vector_store import FaissStore

log = get_logger("eval_retrieval", "eval_retrieval.log")


def evaluate_retriever(ret: Retriever, questions: list[dict], chunks: list[dict], ks: list[int], mode: str) -> tuple[dict, list[dict]]:
    gold = resolve_gold(questions, chunks)
    sec_of = {c["chunk_id"]: (c["paper_id"], c["section"]) for c in chunks}
    rows = []
    kmax = max(ks)
    for q in questions:
        r = ret.retrieve(q["question"], k=kmax, mode=mode)
        ranked = [c["chunk_id"] for c in r.chunks]
        row = {"id": q["id"], "category": q["category"], "max_dense": r.max_dense, "latency_s": r.latency_s,
               "top1": ranked[0] if ranked else None}
        if q["answerable"]:
            g = set(gold[q["id"]])
            gp = set(q["gold_papers"])
            gs = {sec_of[c] for c in g}
            papers = [c["paper_id"] for c in r.chunks]
            secs = [(c["paper_id"], c["section"]) for c in r.chunks]
            for k in ks:
                row[f"hit@{k}"] = M.hit_at_k(ranked, g, k)
                row[f"recall@{k}"] = M.recall_at_k(ranked, g, k)
                row[f"paper_recall@{k}"] = M.paper_recall_at_k(papers, gp, k)
                row[f"section_hit@{k}"] = M.section_hit_at_k(secs, gs, k)
            row["mrr"] = M.mrr(ranked, g)
        rows.append(row)
    df = pd.DataFrame(rows)
    ans = df[df["category"].isin(["single", "comparison"])]
    summary = {"mode": mode, "n_answerable": int(len(ans)), "n_total": int(len(df)),
               "mrr": float(ans["mrr"].mean()), "mean_latency_ms": float(df["latency_s"].mean() * 1000)}
    for k in ks:
        for m in ("hit", "recall", "paper_recall", "section_hit"):
            summary[f"{m}@{k}"] = float(ans[f"{m}@{k}"].mean())
    for cat in ("single", "comparison", "insufficient", "out_of_domain"):
        summary[f"max_dense_mean_{cat}"] = float(df[df.category == cat]["max_dense"].mean())
    return summary, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", action="store_true")
    a = ap.parse_args()
    cfg, ecfg = load_config("rag"), load_config("eval")
    qs = load_benchmark()
    ks = ecfg["recall_ks"]
    emb = Embedder.from_config(cfg)
    chunks = load_jsonl(f"{cfg['corpus']['processed_dir']}/chunks.jsonl")
    store = FaissStore.load(cfg["index"]["path"])
    ret = Retriever.from_config(cfg, store=store, embedder=emb)
    results, per_q = [], {}
    for mode in ecfg["ablation"]["retrieval_modes"]:
        s, rows = evaluate_retriever(ret, qs, chunks, ks, mode)
        s["chunk_size"] = cfg["chunking"]["chunk_size_chars"]
        results.append(s)
        per_q[mode] = rows
        log.info("chunk=%d mode=%s hit@4-ish: hit@3=%.3f hit@5=%.3f MRR=%.3f", s["chunk_size"], mode, s["hit@3"], s["hit@5"], s["mrr"])
    pd.DataFrame(per_q[cfg["retrieval"]["mode"]]).to_csv(resolve("results/metrics/retrieval_per_question.csv"), index=False)
    if a.ablation:
        for cs in ecfg["ablation"]["chunk_sizes"]:
            if cs == cfg["chunking"]["chunk_size_chars"]:
                continue
            c2 = copy.deepcopy(cfg)
            ch, _, _ = build_chunks(c2, chunk_size=cs, overlap=int(cs * 0.17))
            from common.utils import save_jsonl
            p = f"data/processed/ablation/chunks_{cs}.jsonl"
            save_jsonl(ch, p)
            st = build_index(c2, p, f"data/processed/ablation/index_{cs}")
            r2 = Retriever.from_config(c2, store=st, embedder=emb)
            for mode in ecfg["ablation"]["retrieval_modes"]:
                s, _ = evaluate_retriever(r2, qs, ch, ks, mode)
                s["chunk_size"] = cs
                results.append(s)
                log.info("chunk=%d mode=%s hit@3=%.3f MRR=%.3f", cs, mode, s["hit@3"], s["mrr"])
    df = pd.DataFrame(results).sort_values(["chunk_size", "mode"])
    df.to_csv(resolve("results/metrics/retrieval_ablation.csv"), index=False)
    save_json(results, "results/metrics/retrieval_ablation.json")
    print(df[["chunk_size", "mode", "hit@1", "hit@3", "hit@5", "hit@10", "paper_recall@5", "section_hit@3", "mrr"]].to_string(index=False))


if __name__ == "__main__":
    main()
