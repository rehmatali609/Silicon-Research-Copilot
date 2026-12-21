"""Benchmark loading and ground-truth chunk resolution.

Ground truth is stored as verbatim evidence quotes, not chunk ids, so the
benchmark survives re-chunking: a chunk is relevant if it contains a quote
(whitespace/case-normalised). This lets the chunk-size ablation reuse it.
"""
from __future__ import annotations

import re

from common.config import load_config
from common.utils import load_json


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("–", "-").replace("’", "'")).strip().lower()


def load_benchmark(path: str | None = None) -> list[dict]:
    return load_json(path or load_config("eval")["benchmark_path"])["questions"]


def resolve_gold(questions: list[dict], chunks: list[dict]) -> dict[str, list[str]]:
    """Map question id -> list of chunk ids that contain any of its evidence quotes."""
    normed = [(c["chunk_id"], c["paper_id"], _norm(c["text"])) for c in chunks]
    gold: dict[str, list[str]] = {}
    for q in questions:
        ids = []
        for ev in q["evidence"]:
            quote = _norm(ev["quote"])
            hits = [cid for cid, pid, t in normed if pid == ev["paper_id"] and quote in t]
            if not hits:  # quote split across a chunk boundary: fall back to its first half
                half = quote[: max(20, len(quote) // 2)]
                hits = [cid for cid, pid, t in normed if pid == ev["paper_id"] and half in t]
            ids += hits
        gold[q["id"]] = list(dict.fromkeys(ids))
    return gold
