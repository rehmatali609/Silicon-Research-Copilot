"""Section-aware chunking with configurable size and overlap.

Strategy ``section_aware`` never lets a chunk cross a section boundary, so
every chunk has exactly one section label - this is what makes
[PaperID, Section, Page] citations precise. Inside a section, text is packed
sentence-by-sentence up to ``chunk_size_chars``; the last ``overlap_chars``
worth of sentences are repeated at the start of the next chunk so that facts
spanning a boundary are not lost.

Strategy ``fixed`` (used only for the chunking ablation) slides a window of
characters over the whole paper and ignores sections.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from phase2_rag.ingestion.pdf_loader import Block

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")


@dataclass
class Chunk:
    chunk_id: str
    paper_id: str
    title: str
    filename: str
    section: str
    page_start: int
    page_end: int
    evidence_type: str
    text: str
    year: int | None = None
    doi: str | None = None
    venue: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def is_noise(text: str) -> bool:
    """Drop table fragments, axis labels, equations dumps and copyright lines."""
    if len(text) < 40:
        return True
    letters = sum(c.isalpha() for c in text)
    if letters / max(len(text), 1) < 0.55:
        return True
    low = text.lower()
    return any(k in low for k in ("permission to make digital", "creative commons attribution",
                                  "this work is licensed under", "all rights reserved"))


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT.split(text) if s.strip()]


def chunk_blocks(blocks: list[Block], meta: dict, chunk_size: int = 900, overlap: int = 150,
                 min_chunk: int = 200, strategy: str = "section_aware",
                 drop_references: bool = True) -> list[Chunk]:
    """Turn ordered blocks of one paper into chunks carrying full metadata."""
    usable = [b for b in blocks if not (drop_references and b.is_reference) and not is_noise(b.text)]
    pid = meta["paper_id"]
    chunks: list[Chunk] = []

    def emit(sents: list[tuple[str, int]], section: str) -> None:
        text = " ".join(s for s, _ in sents).strip()
        if len(text) < min_chunk and chunks and chunks[-1].section == section:
            return  # tiny tail already covered by overlap
        if len(text) < 60:
            return
        pages = [p for _, p in sents]
        chunks.append(Chunk(
            chunk_id=f"{pid}_C{len(chunks):03d}", paper_id=pid, title=meta["title"],
            filename=meta["filename"], section=section, page_start=min(pages), page_end=max(pages),
            evidence_type=meta.get("evidence_type", "full_text"), text=text,
            year=meta.get("year"), doi=meta.get("doi"), venue=meta.get("venue")))

    if strategy == "fixed":
        sents = [(s, b.page) for b in usable for s in _sentences(b.text)]
        groups = [("(no section: fixed window)", sents)]
    else:
        groups = []
        for b in usable:
            sents = [(s, b.page) for s in _sentences(b.text)]
            if groups and groups[-1][0] == b.section:
                groups[-1][1].extend(sents)
            else:
                groups.append((b.section, sents))

    for section, sents in groups:
        cur: list[tuple[str, int]] = []
        cur_len = 0
        for s, p in sents:
            if cur and cur_len + len(s) + 1 > chunk_size:
                emit(cur, section)
                tail, tail_len = [], 0
                for ts, tp in reversed(cur):          # carry overlap sentences
                    if tail_len + len(ts) > overlap:
                        break
                    tail.insert(0, (ts, tp))
                    tail_len += len(ts) + 1
                cur, cur_len = tail, tail_len
            # very long "sentences" (tables, run-ons) are hard-split
            while len(s) > chunk_size:
                cur.append((s[:chunk_size], p))
                emit(cur, section)
                s = s[chunk_size - overlap:]
                cur, cur_len = [], 0
            cur.append((s, p))
            cur_len += len(s) + 1
        if cur:
            emit(cur, section)
    return chunks
