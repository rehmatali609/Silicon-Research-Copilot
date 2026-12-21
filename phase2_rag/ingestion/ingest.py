"""Build the chunk store: PDFs/abstracts -> blocks -> chunks.jsonl (+ stats).

Usage:  python -m phase2_rag.ingestion.ingest [--chunk-size 900 --overlap 150]
"""
from __future__ import annotations

import argparse
from collections import Counter

import yaml

from common.config import load_config, resolve
from common.utils import get_logger, save_json, save_jsonl
from phase2_rag.chunking.chunker import chunk_blocks
from phase2_rag.ingestion.pdf_loader import load_abstract, load_pdf

log = get_logger("ingest", "ingest.log")


def load_manifest(cfg: dict) -> list[dict]:
    with open(resolve(cfg["corpus"]["manifest"]), encoding="utf-8") as fh:
        return yaml.safe_load(fh)["papers"]


def build_chunks(cfg: dict, chunk_size: int | None = None, overlap: int | None = None,
                 strategy: str | None = None) -> tuple[list[dict], dict, list[dict]]:
    """Return (chunks, stats, blocks_for_phase1)."""
    ch = cfg["chunking"]
    chunk_size = chunk_size or ch["chunk_size_chars"]
    overlap = overlap if overlap is not None else ch["overlap_chars"]
    strategy = strategy or ch["strategy"]
    all_chunks, p1_blocks = [], []
    stats: dict = {"papers": [], "chunk_size": chunk_size, "overlap": overlap, "strategy": strategy}
    for meta in load_manifest(cfg):
        pid = meta["paper_id"]
        if meta.get("status") != "supplied":
            log.warning("%s (%s) not supplied - skipped, never indexed", pid, meta["title"])
            stats["papers"].append({"paper_id": pid, "status": "not_supplied", "chunks": 0,
                                    "evidence_type": meta.get("evidence_type")})
            continue
        if meta.get("evidence_type") == "abstract_only":
            path = resolve(cfg["corpus"]["abstracts_dir"]) / meta["filename"]
            blocks = load_abstract(path, pid)
            n_pages = 0
        else:
            path = resolve(cfg["corpus"]["pdf_dir"]) / meta["filename"]
            if not path.exists():
                raise FileNotFoundError(f"Missing PDF for {pid}: {path}. See data/documents/README.md")
            blocks = load_pdf(path, pid)
            n_pages = max(b.page for b in blocks)
        chunks = chunk_blocks(blocks, meta, chunk_size, overlap, ch["min_chunk_chars"], strategy,
                              ch["drop_references"])
        all_chunks.extend(c.to_dict() for c in chunks)
        p1_blocks.extend({"paper_id": pid, "topic": meta["topic"], "section": b.section,
                          "page": b.page, "text": b.text} for b in blocks if not b.is_reference)
        secs = Counter(c.section for c in chunks)
        stats["papers"].append({"paper_id": pid, "title": meta["title"], "status": "supplied",
                                "evidence_type": meta.get("evidence_type"), "pages": n_pages,
                                "blocks": len(blocks), "reference_blocks_dropped": sum(b.is_reference for b in blocks),
                                "chunks": len(chunks), "sections": len(secs),
                                "chars": sum(len(c.text) for c in chunks)})
        log.info("%s: %d pages, %d blocks, %d chunks, %d sections", pid, n_pages, len(blocks), len(chunks), len(secs))
    stats["total_chunks"] = len(all_chunks)
    return all_chunks, stats, p1_blocks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-size", type=int)
    ap.add_argument("--overlap", type=int)
    ap.add_argument("--strategy", choices=["section_aware", "fixed"])
    ap.add_argument("--out", default=None, help="output jsonl (default data/processed/chunks.jsonl)")
    args = ap.parse_args()
    cfg = load_config("rag")
    chunks, stats, p1 = build_chunks(cfg, args.chunk_size, args.overlap, args.strategy)
    out = args.out or f"{cfg['corpus']['processed_dir']}/chunks.jsonl"
    save_jsonl(chunks, out)
    if args.out is None:
        save_json(stats, "results/metrics/ingestion_stats.json")
        save_jsonl(p1, "data/processed/chunks_p1.jsonl")
    log.info("Wrote %d chunks to %s", len(chunks), out)


if __name__ == "__main__":
    main()
