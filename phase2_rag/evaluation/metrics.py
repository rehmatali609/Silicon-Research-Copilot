"""Evaluation metrics (all implemented here so they are transparent).

Retrieval (answerable questions only):
  hit@k          1 if any gold chunk is in the top-k
  recall@k       |gold chunks in top-k| / |gold chunks|
  paper_recall@k |gold papers with a chunk in top-k| / |gold papers|  (comparison Qs need all papers)
  section_hit@k  1 if a top-k chunk has the same (paper, section) as a gold chunk
  MRR            1 / rank of the first gold chunk (0 if absent from the list)

Generation:
  ROUGE-L F1     longest-common-subsequence F-measure vs the reference answer
  key-fact recall fraction of reference key facts (case-insensitive substrings) in the answer
                 -> used as an automated proxy for technical correctness / completeness
  citation precision  valid & gold-paper citations / all citations
  faithfulness   fraction of answer sentences entailed by the retrieved context (NLI judge)
"""
from __future__ import annotations

import re


def hit_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    return float(any(c in gold for c in ranked[:k]))


def recall_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    return len(gold & set(ranked[:k])) / len(gold) if gold else 0.0


def mrr(ranked: list[str], gold: set[str]) -> float:
    for i, c in enumerate(ranked, 1):
        if c in gold:
            return 1.0 / i
    return 0.0


def paper_recall_at_k(ranked_papers: list[str], gold_papers: set[str], k: int) -> float:
    return len(gold_papers & set(ranked_papers[:k])) / len(gold_papers) if gold_papers else 0.0


def section_hit_at_k(ranked_secs: list[tuple[str, str]], gold_secs: set[tuple[str, str]], k: int) -> float:
    return float(any(s in gold_secs for s in ranked_secs[:k]))


_TOK = re.compile(r"[a-z0-9]+")


def _lcs(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def rouge_l(pred: str, ref: str) -> dict:
    p, r = _TOK.findall(pred.lower()), _TOK.findall(ref.lower())
    l = _lcs(p, r)
    if l == 0:
        return {"p": 0.0, "r": 0.0, "f": 0.0}
    prec, rec = l / len(p), l / len(r)
    return {"p": prec, "r": rec, "f": 2 * prec * rec / (prec + rec)}


def _norm(s: str) -> str:
    return re.sub(r"[\s\-–]+", " ", s.lower().replace("×", "x"))


def key_fact_recall(answer: str, facts: list[str]) -> float | None:
    if not facts:
        return None
    a = _norm(answer)
    return sum(_norm(f) in a for f in facts) / len(facts)
