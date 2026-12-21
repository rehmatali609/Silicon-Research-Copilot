"""FAISS vector store with a side-car metadata file.

``IndexFlatIP`` is exact search; with ~1k chunks it takes <1 ms per query on
CPU, so an approximate index would only add error. Metadata (one dict per
vector, same order) is stored as JSONL next to the index.
"""
from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np

from common.config import resolve
from common.utils import load_json, load_jsonl, save_json, save_jsonl


class FaissStore:
    def __init__(self, dim: int) -> None:
        self.index = faiss.IndexFlatIP(dim)
        self.meta: list[dict] = []

    def add(self, vectors: np.ndarray, metas: list[dict]) -> None:
        if len(vectors) != len(metas):
            raise ValueError("vectors and metadata length mismatch")
        self.index.add(vectors.astype("float32"))
        self.meta.extend(metas)

    def search(self, query_vecs: np.ndarray, k: int) -> list[list[tuple[int, float]]]:
        k = min(k, self.index.ntotal)
        scores, ids = self.index.search(query_vecs.astype("float32"), k)
        return [[(int(i), float(s)) for i, s in zip(row_i, row_s) if i >= 0] for row_i, row_s in zip(ids, scores)]

    def __len__(self) -> int:
        return self.index.ntotal

    def save(self, path: str | Path, info: dict | None = None) -> None:
        p = resolve(path)
        p.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(p / "faiss.index"))
        save_jsonl(self.meta, p / "meta.jsonl")
        save_json(info or {}, p / "info.json")

    @classmethod
    def load(cls, path: str | Path) -> "FaissStore":
        p = resolve(path)
        if not (p / "faiss.index").exists():
            raise FileNotFoundError(f"No index at {p}. Run: python main.py build-index")
        index = faiss.read_index(str(p / "faiss.index"))
        store = cls(index.d)
        store.index = index
        store.meta = load_jsonl(p / "meta.jsonl")
        return store

    @staticmethod
    def info(path: str | Path) -> dict:
        return load_json(resolve(path) / "info.json")
