"""Prompt templates for grounded generation.

The model is shown each retrieved chunk with its chunk id and is told to
(1) use only that context, (2) end every sentence with the id(s) of the chunk(s)
that support it, e.g. [P6_C031], and (3) output the exact token
INSUFFICIENT_EVIDENCE when the context does not answer the question.
Chunk ids are short and copyable, which small models handle far better than
long bibliographic citations; the citation validator later renders them as
[PaperID, Section, p.N] using stored metadata, so page numbers and sections are
never produced by the LLM itself and therefore cannot be invented.
"""
from __future__ import annotations

INSUFFICIENT_TOKEN = "INSUFFICIENT_EVIDENCE"

RAG_SYSTEM = (
    "You are Silicon Research Copilot, a research assistant for RISC-V, processor verification, "
    "machine learning for EDA, VLSI placement and hardware accelerators.\n"
    "Rules:\n"
    "1. Answer ONLY with facts stated in the PASSAGES. Do not use outside knowledge.\n"
    "2. After every sentence, cite the supporting passage id in square brackets, e.g. [P3_C012].\n"
    "   Only use passage ids that appear in the PASSAGES.\n"
    f"3. If the PASSAGES do not contain the answer, reply exactly: {INSUFFICIENT_TOKEN}\n"
    "4. Keep the answer concise (2-4 sentences) and keep technical terms unchanged.\n"
    "Example of the required format:\n"
    "DREAMPlace casts analytical placement as training a neural network [P6_C001]. "
    "It reports over 30x speedup in global placement compared with RePlAce [P6_C001]."
)

BASE_SYSTEM = (
    "You are a research assistant for RISC-V, processor verification, machine learning for EDA, "
    "VLSI placement and hardware accelerators. Answer concisely (2-5 sentences). "
    "If you are not sure of the answer, say so."
)


def format_context(chunks: list[dict], max_chars: int = 900) -> str:
    parts = []
    for c in chunks:
        kind = "abstract only" if c.get("evidence_type") == "abstract_only" else "full text"
        head = f"Passage id: {c['chunk_id']} | {c['title'][:80]} | section: {c['section'][:60]} | page {c['page_start']} | {kind}"
        parts.append(f"{head}\n{c['text'][:max_chars]}")
    return "\n\n".join(parts)


def rag_messages(question: str, chunks: list[dict], max_chars: int = 900) -> list[dict]:
    user = f"PASSAGES:\n{format_context(chunks, max_chars)}\n\nQUESTION: {question}\n\nWrite the answer as full sentences, each ending with its passage id in square brackets."
    return [{"role": "system", "content": RAG_SYSTEM}, {"role": "user", "content": user}]


def base_messages(question: str) -> list[dict]:
    return [{"role": "system", "content": BASE_SYSTEM}, {"role": "user", "content": question}]
