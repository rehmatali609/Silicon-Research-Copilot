"""PDF ingestion: text extraction, cleaning and section identification.

Uses PyMuPDF (AGPL/commercial; free for academic use) because it keeps word
spacing in two-column IEEE/ACM layouts far better than pdfminer.

Every extracted *block* (roughly a paragraph) keeps:
    paper_id, page (1-based, as printed by the PDF viewer), section, text.

Section detection is heuristic and font-aware: a short line whose font is
bold or larger than the page's dominant body size and which looks like a
heading (numbered "3.2", roman "IV.", or a known name such as
"INTRODUCTION") starts a new section. If no heading has been seen yet the
section is "Front matter". Bibliography pages are tagged ``is_reference``.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf  # PyMuPDF

KNOWN_HEADINGS = {
    "abstract", "introduction", "background", "related work", "conclusion",
    "conclusions", "references", "acknowledgment", "acknowledgments",
    "acknowledgement", "acknowledgements", "discussion", "results",
    "experiments", "methods", "methodology", "evaluation", "future work",
    "conclusions and future work", "bibliography", "appendix",
}
REFERENCE_HEADINGS = {"references", "bibliography", "reference"}
NUMBERED = re.compile(r"^(\d{1,2}(\.\d{1,2}){0,3}\.?|[IVX]{1,5}\.|[A-H]\.)\s+[A-Z][\w\-,:;&()'/ ]{2,90}$")
LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "‑": "-", "­": ""}


@dataclass
class Block:
    paper_id: str
    page: int
    section: str
    text: str
    is_reference: bool = False
    meta: dict = field(default_factory=dict)


def clean_text(text: str) -> str:
    """Fix ligatures, hyphenation at line ends and whitespace artefacts."""
    for k, v in LIGATURES.items():
        text = text.replace(k, v)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # de-hyphenate line breaks
    text = re.sub(r"\s*\n\s*", " ", text)                  # join wrapped lines
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def _normalise_heading(line: str) -> str:
    line = re.sub(r"\s+", " ", line).strip()
    return line[:90]


def _font_is_bold(span: dict) -> bool:
    f = span["font"]
    return bool(span["flags"] & 16) or any(k in f for k in ("Bold", "Medi", "Semibold")) \
        or f.endswith("-B") or f[-3:] == "-TB" or f.endswith("TB")


def _clean_line(text: str) -> str:
    """Remove control characters and exotic spaces that some publishers embed."""
    text = "".join(" " if (unicodedata.category(c)[0] in "CZ" and c != "\n") else c for c in text)
    for k, v in LIGATURES.items():
        text = text.replace(k, v)
    return re.sub(r"\s+", " ", text).strip()


BARE_NUMBER = re.compile(r"^\d{1,2}(\.\d{1,2}){0,3}\.?$")


def _is_heading(line: str, size: float, bold: bool, italic: bool, body_size: float) -> bool:
    """Heuristic heading detector (see module docstring)."""
    s = line.strip()
    if len(s) < 4 or len(s) > 90 or size < body_size - 1.2:
        return False
    plain = re.sub(r"^(\d{1,2}(\.\d{1,2}){0,3}\.?|[IVX]{1,5}\.)\s*", "", s).lower().strip(" .:")
    emphasised = bold or italic or size >= body_size + 0.8
    if plain in KNOWN_HEADINGS and (emphasised or s.isupper()):
        return True
    if s.endswith(".") or s.endswith(","):
        return False
    if re.match(r"^[IVX]{1,5}\.\s+[A-Z][A-Z0-9 ,:;&()'/\-]{3,}$", s):      # IEEE "II. RELATED WORK"
        return True
    if re.match(r"^[A-H]\.\s+[A-Z]", s) and (italic or bold) and len(s) < 70:  # IEEE "A. Placement"
        return True
    if NUMBERED.match(s) and emphasised and not re.search(r"\d{3,}", s):
        return True
    return False


def _body_font_size(doc: pymupdf.Document) -> float:
    sizes: Counter = Counter()
    for page in doc:
        for b in page.get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                for sp in l["spans"]:
                    sizes[round(sp["size"], 1)] += len(sp["text"])
    return sizes.most_common(1)[0][0] if sizes else 10.0


def _repeated_lines(doc: pymupdf.Document) -> set[str]:
    """Lines that repeat on many pages (running headers/footers) are dropped."""
    cnt: Counter = Counter()
    for page in doc:
        seen = set()
        for b in page.get_text("blocks"):
            for line in b[4].splitlines():
                key = re.sub(r"\d+", "#", line.strip())
                if 3 < len(key) < 120 and key not in seen:
                    seen.add(key)
                    cnt[key] += 1
    threshold = max(3, int(0.4 * len(doc)))
    return {k for k, c in cnt.items() if c >= threshold}


def load_pdf(path: str | Path, paper_id: str) -> list[Block]:
    """Extract cleaned paragraph blocks with page and section metadata."""
    doc = pymupdf.open(str(path))
    body = _body_font_size(doc)
    repeated = _repeated_lines(doc)
    section = "Front matter"
    in_refs = False
    blocks: list[Block] = []
    for pno, page in enumerate(doc, start=1):
        for b in page.get_text("dict")["blocks"]:
            if b.get("type", 0) != 0:
                continue  # skip images
            buf: list[str] = []
            pending_number = ""
            for l in b.get("lines", []):
                text = _clean_line("".join(sp["text"] for sp in l["spans"]))
                if not text:
                    continue
                if re.sub(r"\d+", "#", text) in repeated:
                    continue
                size = max(sp["size"] for sp in l["spans"])
                bold = any(_font_is_bold(sp) for sp in l["spans"])
                italic = all(sp["flags"] & 2 or "Ital" in sp["font"] or sp["font"].endswith("-I") for sp in l["spans"])
                if bold and BARE_NUMBER.match(text) and size >= body - 0.6:
                    pending_number = text.rstrip(".")      # ACM style: number on its own line
                    continue
                if pending_number:
                    text = f"{pending_number} {text}"
                    pending_number = ""
                if _is_heading(text, size, bold, italic, body):
                    if buf:
                        blocks.append(Block(paper_id, pno, section, clean_text("\n".join(buf)), in_refs))
                        buf = []
                    section = _normalise_heading(text)
                    plain = re.sub(r"^[\dIVX.]+\s*", "", section).lower().strip(" .:")
                    in_refs = plain in REFERENCE_HEADINGS
                    continue
                buf.append(text)
            if buf:
                txt = clean_text("\n".join(buf))
                if len(txt) >= 20:
                    blocks.append(Block(paper_id, pno, section, txt, in_refs))
    doc.close()
    return blocks


def load_abstract(path: str | Path, paper_id: str) -> list[Block]:
    """Abstract-only records are plain-text files; page is reported as 'abstract'."""
    text = clean_text(Path(path).read_text(encoding="utf-8"))
    return [Block(paper_id, 0, "Abstract", text, False, {"abstract_only": True})] if text else []
