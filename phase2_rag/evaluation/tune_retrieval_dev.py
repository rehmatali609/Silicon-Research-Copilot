"""Choose the retrieval mode / hybrid weight on a DEV set that is disjoint from the benchmark.

Dev set = the answerable questions of the Phase-3 SFT training split (LLM-written
questions about non-benchmark chunks; gold = the anchor chunk). The benchmark is not
touched, so the chosen setting is not tuned on the reported test questions.

    python -m phase2_rag.evaluation.tune_retrieval_dev
"""
from __future__ import annotations

import pandas as pd

from common.config import load_config, resolve
from common.utils import load_jsonl, save_json
from phase2_rag.evaluation import metrics as M
from phase2_rag.retrieval.retriever import Retriever


def main(n: int = 200) -> None:
    cfg = load_config("rag")
    ret = Retriever.from_config(cfg)
    dev = [e for e in load_jsonl(load_config("peft")["dataset"]["train_path"]) if e["kind"] == "answerable"][:n]
    rows = []
    for mode, alpha in [("dense", None), ("bm25", None), ("hybrid", 0.3), ("hybrid", 0.5), ("hybrid", 0.7)]:
        if alpha is not None:
            ret.alpha = alpha
        hits = {k: [] for k in (1, 3, 5)}
        rr = []
        for e in dev:
            r = ret.retrieve(e["question"], k=10, mode=mode)
            ranked = [c["chunk_id"] for c in r.chunks]
            g = set(e["anchor_ids"])
            for k in hits:
                hits[k].append(M.hit_at_k(ranked, g, k))
            rr.append(M.mrr(ranked, g))
        rows.append({"mode": mode, "alpha": alpha, "n_dev": len(dev), **{f"hit@{k}": sum(v) / len(v) for k, v in hits.items()},
                     "mrr": sum(rr) / len(rr)})
        print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(resolve("results/metrics/retrieval_dev_tuning.csv"), index=False)
    best = df.sort_values(["hit@3", "mrr"], ascending=False).iloc[0].to_dict()
    save_json({"rows": rows, "best": best}, "results/metrics/retrieval_dev_tuning.json")
    print("best on dev:", best)


if __name__ == "__main__":
    main()
