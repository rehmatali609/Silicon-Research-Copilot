"""Phase 2 tests.  Fast tests need only the PDFs; `slow` tests need the embedding model + index."""
from pathlib import Path

import pytest

from common.config import load_config, resolve
from common.utils import load_jsonl
from phase2_rag.chunking.chunker import chunk_blocks, is_noise
from phase2_rag.citation_validation import validator as cv
from phase2_rag.evaluation import metrics as M
from phase2_rag.evaluation.benchmark import load_benchmark, resolve_gold
from phase2_rag.ingestion.pdf_loader import Block, clean_text, load_abstract, load_pdf

CFG = load_config("rag")
PDF_DIR = resolve(CFG["corpus"]["pdf_dir"])
DREAMPLACE = PDF_DIR / "DREAMPlace-Deep Learning Toolkit-Enabled GPU Acceleration for Modern VLSI Placement.pdf"
needs_pdf = pytest.mark.skipif(not DREAMPLACE.exists(), reason="corpus PDFs not copied to data/documents/pdfs")
CHUNKS = resolve("data/processed/chunks.jsonl")
needs_chunks = pytest.mark.skipif(not CHUNKS.exists(), reason="run `python main.py ingest` first")


def test_clean_text_dehyphenates_and_fixes_ligatures():
    assert clean_text("place-\nment uses eﬃcient") == "placement uses efficient"


@needs_pdf
def test_pdf_loading_pages_and_sections():
    blocks = load_pdf(DREAMPLACE, "P6")
    assert blocks and all(b.paper_id == "P6" for b in blocks)
    assert {b.page for b in blocks} == set(range(1, 7))          # 6-page paper, pages preserved
    secs = {b.section for b in blocks}
    assert "1 INTRODUCTION" in secs and "3.4 Legalization" in secs
    assert any(b.is_reference for b in blocks)                    # bibliography detected
    assert any("30× speedup" in b.text for b in blocks)


@needs_pdf
def test_chunking_respects_size_sections_and_metadata():
    blocks = load_pdf(DREAMPLACE, "P6")
    meta = {"paper_id": "P6", "title": "DREAMPlace", "filename": DREAMPLACE.name, "evidence_type": "full_text"}
    chunks = chunk_blocks(blocks, meta, chunk_size=600, overlap=100)
    assert len(chunks) > 10
    assert all(len(c.text) <= 600 + 350 for c in chunks)          # sentence packing may overflow by one sentence
    assert all(not c.section.startswith("REFERENCES") for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert all(c.page_start <= c.page_end for c in chunks)
    # overlap: consecutive chunks of the same section share text
    same = [(a, b) for a, b in zip(chunks, chunks[1:]) if a.section == b.section]
    assert any(b.text[:40] in a.text for a, b in same)
    big = chunk_blocks(blocks, meta, chunk_size=1400, overlap=200)
    assert len(big) < len(chunks)                                 # chunk size is configurable


def test_abstract_only_record(tmp_path: Path):
    p = tmp_path / "A1.txt"
    p.write_text("Eyeriss is a spatial architecture for energy-efficient CNN dataflow. " * 5)
    blocks = load_abstract(p, "A1")
    meta = {"paper_id": "A1", "title": "Abstract record", "filename": "A1.txt", "evidence_type": "abstract_only"}
    ch = chunk_blocks(blocks, meta, 900, 150)
    assert ch and ch[0].evidence_type == "abstract_only" and ch[0].section == "Abstract"
    r = cv.render("RS dataflow [A1_C000].", [ch[0].to_dict()])
    assert "abstract" in r and "p." not in r                      # never invents a page for an abstract


def test_noise_filter():
    assert is_noise("12.3 45.6 78.9 10.1 11.2 13.4 15.6 17.8 19.0 21.2")
    assert not is_noise("Placement determines the locations of standard cells in the physical layout.")


RET = [{"chunk_id": "P6_C001", "paper_id": "P6", "section": "ABSTRACT", "page_start": 1, "page_end": 1,
        "evidence_type": "full_text", "text": "DREAMPlace achieves over 30x speedup in global placement."},
       {"chunk_id": "P5_C020", "paper_id": "P5", "section": "3.2. Overview of Our Approach", "page_start": 3,
        "page_end": 3, "evidence_type": "full_text", "text": "the reward is a negative weighted sum"}]


def test_citation_validation_removes_hallucinated_ids():
    ans = "DREAMPlace is 30x faster [P6_C001]. It uses RL [P9_C123]."
    cleaned, rep = cv.validate(ans, RET)
    assert rep.valid_ids == ["P6_C001"] and rep.invalid_ids == ["P9_C123"]
    assert "P9_C123" not in cleaned and rep.precision == 0.5 and not rep.format_ok


def test_citation_rendering_uses_stored_metadata_only():
    out = cv.render("Speedup [P6_C001]. Reward [P5_C020].", RET)
    assert "[P6, ABSTRACT, p.1]" in out and "[P5, 3.2. Overview of Our Approach, p.3]" in out


def test_citation_extraction_variants():
    assert cv.extract_citations("x [P1_C002, P3_C011] y [CONTEXT_P5_C006]") == ["P1_C002", "P3_C011", "P5_C006"]


def test_metrics():
    assert M.hit_at_k(["a", "b", "c"], {"c"}, 2) == 0 and M.hit_at_k(["a", "b", "c"], {"c"}, 3) == 1
    assert M.mrr(["a", "b", "c"], {"b"}) == 0.5
    assert M.recall_at_k(["a", "b"], {"a", "z"}, 2) == 0.5
    assert abs(M.rouge_l("the cat sat", "the cat sat")["f"] - 1) < 1e-9
    assert M.key_fact_recall("over 30× speedup vs RePlAce", ["30x", "RePlAce", "GPU"]) == pytest.approx(2 / 3)


@needs_chunks
def test_benchmark_size_and_gold_resolution():
    qs = load_benchmark()
    assert 30 <= len(qs) <= 50
    gold = resolve_gold(qs, load_jsonl(CHUNKS))
    for q in qs:
        if q["answerable"]:
            assert gold[q["id"]], f"evidence quote of {q['id']} not found in any chunk"
            assert {g.split("_")[0] for g in gold[q["id"]]} == set(q["gold_papers"])


@needs_chunks
def test_chunk_metadata_complete():
    for c in load_jsonl(CHUNKS):
        for k in ("chunk_id", "paper_id", "title", "filename", "section", "page_start", "page_end", "evidence_type", "text"):
            assert c.get(k) not in (None, ""), (c["chunk_id"], k)


@pytest.mark.slow
def test_retrieval_and_threshold_fallback():
    from phase2_rag.retrieval.retriever import Retriever

    r = Retriever.from_config(CFG)
    good = r.retrieve("How much faster is DREAMPlace than RePlAce in global placement?")
    assert good.sufficient and any(c["paper_id"] == "P6" for c in good.chunks)
    assert len(good.chunks) == CFG["retrieval"]["top_k"]
    assert all("page_start" in c and "section" in c for c in good.chunks)
    bad = r.retrieve("What is a good recipe for chocolate chip cookies?")
    assert not bad.sufficient and bad.max_dense < CFG["retrieval"]["similarity_threshold"]


@pytest.mark.slow
def test_pipeline_guardrails_without_llm():
    from phase2_rag.pipeline import Copilot

    c = Copilot(load_llm=False)
    a = c.ask("Who won the 2018 FIFA World Cup?")          # gate fires before the LLM is needed
    assert a.status == "out_of_domain" and a.raw_answer == ""
