"""Embed chunks and build the FAISS index.  Usage: python -m phase2_rag.build_index"""
from __future__ import annotations

import argparse

from common.config import load_config
from common.utils import get_logger, load_jsonl, timer
from phase2_rag.embeddings.embedder import Embedder
from phase2_rag.retrieval.vector_store import FaissStore

log = get_logger("build_index", "build_index.log")


def build_index(cfg: dict, chunks_path: str | None = None, index_path: str | None = None) -> FaissStore:
    chunks = load_jsonl(chunks_path or f"{cfg['corpus']['processed_dir']}/chunks.jsonl")
    emb = Embedder.from_config(cfg)
    with timer() as t:
        # The section title is prepended so headings contribute to the embedding.
        vecs = emb.embed_passages([f"{c['section']}. {c['text']}" for c in chunks])
    store = FaissStore(emb.dim)
    store.add(vecs, chunks)
    store.save(index_path or cfg["index"]["path"],
               {"embedding_model": emb.model_name, "dim": emb.dim, "n_vectors": len(store),
                "embed_seconds": round(t["s"], 2)})
    log.info("Indexed %d chunks (dim=%d) in %.1fs", len(store), emb.dim, t["s"])
    return store


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks")
    ap.add_argument("--index")
    a = ap.parse_args()
    build_index(load_config("rag"), a.chunks, a.index)
