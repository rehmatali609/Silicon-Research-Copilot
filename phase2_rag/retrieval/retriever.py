"""Retriever: dense (FAISS), sparse (BM25) or hybrid, with an evidence threshold.

Hybrid fusion: both score lists are min-max normalised over the candidate
pool and combined as  s = alpha * dense + (1 - alpha) * bm25.

Insufficient-evidence gate: the *raw dense cosine* of the best chunk is
compared to ``similarity_threshold``. Raw cosine (not the fused score) is used
because it is comparable across queries; fused scores are relative.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi

from phase2_rag.embeddings.embedder import Embedder
from phase2_rag.retrieval.vector_store import FaissStore

TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
STOP = set("a an the of in on for to and or is are was were be by with as at from that this which what how why does do it its into than then these those their there can".split())


def bm25_tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


@dataclass
class RetrievalResult:
    query: str
    chunks: list[dict]                 # metadata + text + scores, best first
    max_dense: float
    sufficient: bool
    latency_s: float
    mode: str
    extra: dict = field(default_factory=dict)


class Retriever:
    def __init__(self, store: FaissStore, embedder: Embedder, top_k: int = 4, mode: str = "hybrid",
                 alpha: float = 0.7, threshold: float = 0.6, pool: int = 30) -> None:
        self.store, self.embedder = store, embedder
        self.top_k, self.mode, self.alpha, self.threshold, self.pool = top_k, mode, alpha, threshold, pool
        self.bm25 = BM25Okapi([bm25_tokenize(m["section"] + " " + m["text"]) for m in store.meta])

    @classmethod
    def from_config(cls, cfg: dict, store: FaissStore | None = None, embedder: Embedder | None = None) -> "Retriever":
        r = cfg["retrieval"]
        store = store or FaissStore.load(cfg["index"]["path"])
        embedder = embedder or Embedder.from_config(cfg)
        return cls(store, embedder, r["top_k"], r["mode"], r["hybrid_alpha"], r["similarity_threshold"], r["candidate_pool"])

    def _dense_all(self, qv: np.ndarray) -> np.ndarray:
        n = len(self.store)
        res = self.store.search(qv, n)[0]
        dense = np.zeros(n, dtype="float32")
        for i, s in res:
            dense[i] = s
        return dense

    def retrieve(self, query: str, k: int | None = None, mode: str | None = None) -> RetrievalResult:
        k = k or self.top_k
        mode = mode or self.mode
        t0 = time.perf_counter()
        qv = self.embedder.embed_queries([query])
        dense = self._dense_all(qv)
        if mode == "dense":
            score = dense
        else:
            bm = np.asarray(self.bm25.get_scores(bm25_tokenize(query)), dtype="float32")
            if mode == "bm25":
                score = bm
            else:
                pool = set(np.argsort(-dense)[: self.pool]) | set(np.argsort(-bm)[: self.pool])
                idx = np.array(sorted(pool))

                def norm(x: np.ndarray) -> np.ndarray:
                    lo, hi = x[idx].min(), x[idx].max()
                    return (x - lo) / (hi - lo + 1e-9)

                score = np.full_like(dense, -1.0)
                score[idx] = self.alpha * norm(dense)[idx] + (1 - self.alpha) * norm(bm)[idx]
        order = np.argsort(-score)[:k]
        chunks = []
        for rank, i in enumerate(order, start=1):
            m = dict(self.store.meta[int(i)])
            m.update(rank=rank, score=float(score[i]), dense_score=float(dense[i]))
            chunks.append(m)
        max_dense = float(dense.max()) if len(dense) else 0.0
        return RetrievalResult(query, chunks, max_dense, max_dense >= self.threshold,
                               time.perf_counter() - t0, mode)
