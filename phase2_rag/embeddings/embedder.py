"""Dense embeddings with a sentence-transformers model (default bge-small-en-v1.5).

bge models are trained with an instruction prefix for *queries* only; passages
are embedded as-is. Vectors are L2-normalised so inner product == cosine.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=2)
def _load(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device="cpu")


class Embedder:
    def __init__(self, model_name: str, query_instruction: str = "", batch_size: int = 32,
                 normalize: bool = True) -> None:
        self.model_name = model_name
        self.query_instruction = query_instruction
        self.batch_size = batch_size
        self.normalize = normalize
        self.model = _load(model_name)

    @classmethod
    def from_config(cls, cfg: dict) -> "Embedder":
        e = cfg["embeddings"]
        return cls(e["model_name"], e.get("query_instruction", ""), e["batch_size"], e["normalize"])

    @property
    def dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=self.normalize,
                                 show_progress_bar=False, convert_to_numpy=True).astype("float32")

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self.embed_passages([self.query_instruction + t for t in texts])
