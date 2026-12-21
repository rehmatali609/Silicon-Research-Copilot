"""Silicon Research Copilot: the integrated question-answering pipeline.

    query -> out-of-domain gate -> retrieval (top-k, hybrid) -> evidence threshold
          -> grounded prompt -> LLM (base or base+LoRA) -> citation validation
          -> claim verification -> rendered answer + evidence + log record

Every decision point records *why* it fired so that evaluation and the UI can
show it. The Copilot is a literature assistant: it does not run verification,
placement or any EDA tool.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np

from common.config import load_config
from common.utils import get_logger
from phase2_rag.citation_validation import validator as cv
from phase2_rag.embeddings.embedder import Embedder
from phase2_rag.generation.llm import LocalLLM
from phase2_rag.generation.prompts import INSUFFICIENT_TOKEN, base_messages, rag_messages
from phase2_rag.retrieval.retriever import Retriever

log = get_logger("copilot", "copilot.log")


@dataclass
class CopilotAnswer:
    question: str
    status: str                       # answered | insufficient_evidence | out_of_domain | no_rag
    answer: str                       # rendered for display
    raw_answer: str                   # model output before validation
    evidence: list[dict] = field(default_factory=list)
    citation: dict = field(default_factory=dict)
    claims: list[dict] = field(default_factory=list)
    scores: dict = field(default_factory=dict)
    latency: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class Copilot:
    def __init__(self, use_rag: bool = True, adapter: str | None = None, cfg: dict | None = None,
                 llm: LocalLLM | None = None, retriever: Retriever | None = None, load_llm: bool = True) -> None:
        self.cfg = cfg or load_config("rag")
        self.use_rag = use_rag
        g = self.cfg["generation"]
        self.embedder = retriever.embedder if retriever else Embedder.from_config(self.cfg)
        self.retriever = retriever or (Retriever.from_config(self.cfg, embedder=self.embedder))
        self.llm = llm or (LocalLLM(g["model_name"], adapter, g["max_new_tokens"], g["repetition_penalty"])
                           if load_llm else None)
        gr = self.cfg["guardrails"]
        self.ood_threshold = gr["ood_threshold"]
        self.proto_vecs = self.embedder.embed_passages(gr["domain_prototypes"])
        self.msgs = self.cfg["citation"]

    def domain_score(self, question: str) -> float:
        q = self.embedder.embed_queries([question])[0]
        return float(np.max(self.proto_vecs @ q))

    def ask(self, question: str, top_k: int | None = None) -> CopilotAnswer:
        t0 = time.perf_counter()
        cfgd = {"use_rag": self.use_rag, "adapter": getattr(self.llm, "adapter_path", None),
                "model": getattr(self.llm, "model_name", None)}
        if not self.use_rag:                                  # C1: closed-book baseline
            text, gi = self.llm.chat(base_messages(question))
            return CopilotAnswer(question, "no_rag", text, text, latency={"total_s": time.perf_counter() - t0, **gi},
                                 config=cfgd)

        dscore = self.domain_score(question)
        ret = self.retriever.retrieve(question, top_k)
        scores = {"domain_score": round(dscore, 4), "max_dense": round(ret.max_dense, 4),
                  "threshold": self.retriever.threshold, "ood_threshold": self.ood_threshold}
        lat = {"retrieval_s": ret.latency_s}
        if dscore < self.ood_threshold and not ret.sufficient:
            return CopilotAnswer(question, "out_of_domain", self.msgs["out_of_domain_message"], "",
                                 ret.chunks, scores=scores, latency={**lat, "total_s": time.perf_counter() - t0}, config=cfgd)
        if not ret.sufficient:
            return CopilotAnswer(question, "insufficient_evidence", self.msgs["insufficient_evidence_message"], "",
                                 ret.chunks, scores={**scores, "gate": "similarity_threshold"},
                                 latency={**lat, "total_s": time.perf_counter() - t0}, config=cfgd)

        g = self.cfg["generation"]
        raw, gi = self.llm.chat(rag_messages(question, ret.chunks, g["max_context_chars_per_chunk"]))
        lat.update(gi)
        if INSUFFICIENT_TOKEN in raw.upper().replace(" ", "_") or raw.strip().lower().startswith("insufficient evidence"):
            return CopilotAnswer(question, "insufficient_evidence", self.msgs["insufficient_evidence_message"], raw,
                                 ret.chunks, scores={**scores, "gate": "llm_abstained"},
                                 latency={**lat, "total_s": time.perf_counter() - t0}, config=cfgd)

        cleaned, rep = cv.validate(raw, ret.chunks)
        claims = cv.verify_claims(cleaned, ret.chunks, self.embedder, self.msgs["claim_support_threshold"])
        rendered = cv.render(cleaned, ret.chunks)
        unsupported = [c for c in claims if not c["supported"]]
        if not rep.valid_ids:
            rendered += "\n\n[Warning: the model gave no valid citation; treat this answer as unverified.]"
        elif unsupported:
            rendered += f"\n\n[Note: {len(unsupported)} sentence(s) could not be matched to the cited evidence.]"
        lat["total_s"] = time.perf_counter() - t0
        citation = {"cited": rep.cited_ids, "valid": rep.valid_ids, "invalid": rep.invalid_ids,
                    "precision": rep.precision, "format_ok": rep.format_ok,
                    "n_sentences": rep.n_sentences, "n_cited_sentences": rep.n_cited_sentences}
        log.info("Q=%r status=answered valid=%s invalid=%s %.1fs", question[:60], rep.valid_ids, rep.invalid_ids, lat["total_s"])
        return CopilotAnswer(question, "answered", rendered, raw, ret.chunks, citation, claims, scores, lat, cfgd)
