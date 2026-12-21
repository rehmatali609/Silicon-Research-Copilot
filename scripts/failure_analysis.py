"""Dump the worst benchmark cases (real outputs) to results/metrics/failure_candidates.md.

The team (and the report) then picks 2-3 of these and writes the root-cause analysis in
results/metrics/failure_cases.md. Nothing in the candidates file is edited by hand.

    python -m scripts.failure_analysis
"""
from __future__ import annotations

import pandas as pd

from common.config import resolve
from common.utils import load_jsonl
from phase2_rag.evaluation.benchmark import load_benchmark, resolve_gold


def main() -> None:
    df = pd.read_csv(resolve("results/metrics/benchmark_per_question.csv"))
    qs = {q["id"]: q for q in load_benchmark()}
    gold = resolve_gold(list(qs.values()), load_jsonl("data/processed/chunks.jsonl"))
    gens = {}
    for c in ("C2", "C3"):
        p = resolve(f"results/metrics/generations_{c}.jsonl")
        if p.exists():
            gens[c] = {g["id"]: g for g in load_jsonl(p)}
    lines = ["# Failure candidates (auto-generated from real benchmark outputs)\n"]
    for c, G in gens.items():
        d = df[df.config == c].copy()
        d["badness"] = (1 - d.key_fact_recall.fillna(1)) + d.refused.astype(float) * d.category.isin(["single", "comparison"]) \
            + (~d.refused.astype(bool)).astype(float) * d.category.isin(["insufficient", "out_of_domain"]) * 2
        for _, r in d.sort_values("badness", ascending=False).head(8).iterrows():
            g, q = G[r.id], qs[r.id]
            lines += [f"## {c} {r.id} ({q['category']}) badness={r.badness:.2f}",
                      f"**Question:** {q['question']}", f"**Status:** {g['status']}  scores={g['scores']}",
                      f"**Raw model output:** {g['raw_answer'][:700]!r}", f"**Rendered answer:** {g['answer'][:500]!r}",
                      f"**Gold chunks:** {gold[r.id]}", f"**Retrieved:** {[e['chunk_id'] for e in g['evidence']]}",
                      f"**Citation:** {g.get('citation')}", f"**Metrics:** key_fact_recall={r.key_fact_recall} rougeL={r.rougeL_f} "
                      f"faithfulness={r.get('faithfulness')}", f"**Reference:** {q['reference_answer']}", ""]
    resolve("results/metrics/failure_candidates.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote results/metrics/failure_candidates.md")


if __name__ == "__main__":
    main()
