"""Citation enforcement and claim-level verification.

1. ``extract_citations``  - find [P6_C031]-style ids in the answer.
2. ``validate``           - every cited id must be one of the chunks actually
   retrieved for this question; invalid ids (hallucinated, or from another
   question) are removed and reported.
3. ``render``             - replace ids with [PaperID, Section, p.N] taken from
   the stored chunk metadata (abstract-only evidence is marked "abstract").
4. ``verify_claims``      - (bonus) split the answer into sentences; a sentence
   is *supported* if its embedding has cosine >= threshold with at least one
   chunk it cites (uncited sentences are checked against all retrieved chunks
   and flagged as uncited).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

ID_RE = re.compile(r"\[((?:P|A)\d+_C\d+)\]")
LOOSE_ID_RE = re.compile(r"(?:(?<=_)|(?<![A-Za-z0-9_]))((?:P|A)\d+_C\d+)(?![0-9])")
SENT_RE = re.compile(r"(?<=[.!?])\s+|(?<=\])\s+(?=[A-Z])")


@dataclass
class CitationReport:
    cited_ids: list[str]
    valid_ids: list[str]
    invalid_ids: list[str]
    n_sentences: int
    n_cited_sentences: int
    format_ok: bool
    claims: list[dict] = field(default_factory=list)

    @property
    def precision(self) -> float | None:
        return len(self.valid_ids) / len(self.cited_ids) if self.cited_ids else None


def extract_citations(answer: str) -> list[str]:
    """Bracketed ids, plus bare ids or grouped ids like [P1_C2, P1_C3]."""
    ids = []
    for grp in re.findall(r"\[([^\]]+)\]", answer):
        ids += LOOSE_ID_RE.findall(grp)
    return list(dict.fromkeys(ids))


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_RE.split(text) if len(s.strip()) > 3]


def validate(answer: str, retrieved: list[dict]) -> tuple[str, CitationReport]:
    """Remove ids that were not retrieved; return cleaned answer + report."""
    allowed = {c["chunk_id"] for c in retrieved}
    cited = extract_citations(answer)
    valid = [c for c in cited if c in allowed]
    invalid = [c for c in cited if c not in allowed]
    cleaned = answer
    for bad in invalid:
        cleaned = re.sub(rf",?\s*\b{re.escape(bad)}\b", "", cleaned)
    cleaned = re.sub(r"\[\s*,?\s*\]", "", cleaned)
    sents = split_sentences(cleaned)
    n_cited = sum(1 for s in sents if extract_citations(s))
    fmt_ok = bool(valid) and not invalid and n_cited >= max(1, int(0.5 * len(sents)))
    return cleaned, CitationReport(cited, valid, invalid, len(sents), n_cited, fmt_ok)


def render(answer: str, retrieved: list[dict]) -> str:
    """[P6_C031] -> [P6, §4.1 Placement Acceleration, p.5]"""
    meta = {c["chunk_id"]: c for c in retrieved}

    def label(cid: str) -> str:
        c = meta.get(cid)
        if not c:
            return cid
        page = "abstract" if c.get("evidence_type") == "abstract_only" else (
            f"p.{c['page_start']}" if c["page_start"] == c["page_end"] else f"pp.{c['page_start']}-{c['page_end']}")
        return f"{c['paper_id']}, {c['section'][:48]}, {page}"

    def repl(m: re.Match) -> str:
        ids = LOOSE_ID_RE.findall(m.group(1))
        return "[" + "; ".join(label(i) for i in ids) + "]" if ids else m.group(0)

    return re.sub(r"\[([^\]]+)\]", repl, answer)


def verify_claims(answer: str, retrieved: list[dict], embedder, threshold: float = 0.55) -> list[dict]:
    sents = split_sentences(answer)
    if not sents or not retrieved:
        return []
    by_id = {c["chunk_id"]: i for i, c in enumerate(retrieved)}
    chunk_vecs = embedder.embed_passages([c["text"] for c in retrieved])
    sent_plain = [ID_RE.sub("", LOOSE_ID_RE.sub("", s)).strip() for s in sents]
    sent_vecs = embedder.embed_passages(sent_plain)
    out = []
    for s, v in zip(sents, sent_vecs):
        cites = [c for c in extract_citations(s) if c in by_id]
        idx = [by_id[c] for c in cites] if cites else list(range(len(retrieved)))
        sims = chunk_vecs[idx] @ v
        best = float(np.max(sims))
        out.append({"sentence": s, "cited": cites, "best_similarity": round(best, 3),
                    "supported": best >= threshold, "uncited": not cites})
    return out
