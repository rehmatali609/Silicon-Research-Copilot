# Requirement-to-implementation compliance matrix

Source of authority: *DS462 Gen AI With LLM, Semester Project Handout* (GIKI FCSE, 7 pages).
"Handout" rows are instructor requirements; "Team brief" rows come from our own project brief
and are not claimed to be instructor requirements. Status legend: **Done** = implemented and
executed with evidence in `results/`; **Done (CPU)** = executed, but on CPU rather than the GPU
the handout suggests; **Partial** = implemented, not fully executed or needs team action.
Final statuses are confirmed in `docs/verification_report.md`.

## Interpretation of ambiguous handout points

1. **Track.** Tracks 1-3 do not include our domain. We follow **Track 1 (Scientific Literature
   Copilot)** because our assistant answers questions over research papers with
   [PaperID, Sec] citations. The track's toy tasks are adapted to our corpus: topic
   classification of paragraphs (encoder), next-token LM on paper text (decoder) and
   paragraph to section-heading generation as the one-line TL;DR task (encoder-decoder).
2. **Corpus size.** Track 1 mentions 30-50 arXiv PDFs; we use the 16 domain papers supplied
   by the team (all full text). This is a documented deviation.
3. **Citation format.** Phase 2 asks for inline chunk citations such as [Doc2_Chunk4]; Track 1
   asks for [PaperID, Sec]. We do both: the LLM writes chunk ids ([P6_C031]) which are
   validated and rendered as [P6, Section, p.N].
4. **GPU.** Phase 3 says "free GPU tiers" and the rubric says "trains LoRA/QLoRA on GPU". No
   GPU was available in our build environment, so LoRA was executed on CPU and a Colab QLoRA
   notebook is provided for the GPU run.
5. **Video length.** "7-10 minutes" per video vs "none should exceed 12 minutes (jointly for a
   group of three)". For our two-member group we target about 9 minutes per video.
6. **Group size.** The handout allows 2-3 students; we are two, so every walkthrough segment
   is split between two speakers.

## Matrix

| # | Requirement (source) | Implementation | Test / evidence | Report section |
|---|---|---|---|---|
| 1 | Encoder-only BERT-style classifier (Handout P1.1) | `phase1_transformers/models/encoder_only.py` | `test_phase1.py`, `results/phase1/encoder_only/*`, `phase1_eval.json` | IV |
| 2 | Decoder-only GPT-style causal LM with look-ahead mask (P1.2) | `models/decoder_only.py`, `models/masks.py` | `test_causal_attention_has_no_lookahead`, `results/phase1/decoder_only/*` | IV |
| 3 | Encoder-decoder with cross-attention + causal target mask (P1.3) | `models/encoder_decoder.py`, `models/layers.py` | `test_forward_shapes_all_variants`, `results/phase1/encoder_decoder/*` | IV |
| 4 | Explicit tokenization/embeddings, PE, scaled dot-product MHA, FFN, residual+LN, padding/causal masks (P1 rules) | `tokenization.py`, `positional.py`, `attention.py`, `layers.py`, `masks.py` (no `nn.Transformer`) | 15 unit tests | IV |
| 5 | Cite minGPT / Annotated Transformer if referenced (P1 rules) | Code written by us following Vaswani et al.; references listed | report references | References |
| 6 | d_model 128-256, layers 2-4, heads 2-4, seq 128-256 (P1 constraints) | `configs/phase1.yaml`: 128 / 2 / 4 / 128 | config | IV, Table I |
| 7 | Train/val loss curves + >= 3 sanity checks per variant (P1 deliverable) | `train.py` | `results/figures/phase1_loss_curves.png`, `sanity_checks.json` (5 each) | IV, Fig. 2 |
| 8 | Open-weights LLM (P2) | Qwen2.5-0.5B-Instruct (Apache-2.0) | `configs/rag.yaml` | V |
| 9 | Parse PDFs, clean artefacts, chunk with overlap, keep Doc ID / Section / Page (P2.1) | `ingestion/pdf_loader.py`, `chunking/chunker.py` | `test_pdf_loading_pages_and_sections`, `test_chunking_*`, `ingestion_stats.json` | V |
| 10 | Dense embeddings (bge-small / MiniLM) in FAISS or Chroma, top-k (P2.2) | bge-small-en-v1.5 + FAISS IndexFlatIP, top-k=4 | `test_retrieval_and_threshold_fallback` | V |
| 11 | Prompt forcing context-only answers + inline chunk citations (P2.3) | `generation/prompts.py` | generations in `results/metrics/generations_C2.jsonl` | V |
| 12 | Similarity threshold -> "Insufficient evidence" fallback (P2.3) | `retriever.py` (threshold), `pipeline.py` | `test_pipeline_guardrails_without_llm`, benchmark insufficient category | V-B, VIII-B |
| 13 | 30-50 Q&A benchmark with ground-truth chunk ids (P2.4) | `data/evaluation/benchmark.json` (43 Qs) + quote-based gold resolution | `test_benchmark_size_and_gold_resolution` | VIII, Tables III-IV |
| 14 | Recall@k or MRR; faithfulness / citation accuracy (P2.4) | `eval_retrieval.py`, `run_benchmark.py`, `metrics.py` | `retrieval_ablation.csv`, `benchmark_scores.csv` | VIII, Tables III-IV |
| 15 | Instruction dataset of 300-800 examples; manual verification of val split if LLM-assisted (P3.1) | `phase3_peft/dataset/build_dataset.py` | `sft_dataset_stats.json`, `test_dataset_size_and_format`; manual sheet `data/evaluation/sft_val_manual_check.csv` (**team action**) | VI |
| 16 | QLoRA 4-bit or 16-bit LoRA (we ran fp32 LoRA on CPU; QLoRA notebook not run); log trainable %, r, alpha, target modules, loss curves (P3.2) | `training/train_lora.py`, `configs/peft.yaml`, Colab notebook | `lora_training_summary.json`, `phase3_lora_loss.png` | VI-B, Table II, Fig. 3 |
| 17 | Saved adapter checkpoints (rubric 3) | `results/phase3/adapter/` | `test_adapter_reload_and_inference` | VI |
| 18 | Plug adapter into RAG, same benchmark, side-by-side table Base RAG vs PEFT RAG: format compliance, citation accuracy, ROUGE/BERTScore/LLM-judge faithfulness (P3.3) | `run_benchmark.py` C2 vs C3 (ROUGE-L + NLI faithfulness) | `benchmark_scores.csv` | VIII-B, Table IV |
| 19 | Track 1 metrics: section-level Recall@k, [PaperID, Sec] citation precision, ROUGE/faithfulness, cross-paper conflation (rubric 4) | `section_hit@k`, `citation_gold_section_precision`, `rougeL_f`, `faithfulness`, `cross_paper_conflation_rate` | `retrieval_ablation.csv`, `benchmark_scores.csv` | VIII, Tables III-IV |
| 20 | Failure-mode analysis with root causes (rubric 4) | `scripts/failure_analysis.py` (ranks candidates) + hand-written analysis | `results/metrics/failure_cases.md` | IX |
| 21 | Ablation across chunking, top-k, base vs PEFT (CEP WP3) | chunk size {500, 900, 1400} x {dense, BM25, hybrid} x k {1,3,5,10}; C2 vs C3 | `retrieval_ablation.csv`, `retrieval_ablation.png` | VIII, Tables III-IV |
| 22 | Codebase split into phase1_transformers/, phase2_rag/, phase3_peft/ + requirements.txt + README (Deliverable 1) | repository layout | ZIP | - |
| 23 | IEEE report 4-6 pages: architecture, P1 loss curves, P2 design, P3 hyper-parameters + before/after tables, error analysis (Deliverable 2) | `Silicon_Research_Copilot_IEEE_Report.docx` | page count checked after rendering | all |
| 24 | Video 1 and Video 2 content, every member explains own code (Deliverables 3-4) | `docs/video_scripts.md` | **team action**: record | - |
| 25 | Bonus: hybrid BM25 + dense (+4) | `retriever.py` | ablation | V |
| 26 | Bonus: Streamlit UI (+3) | `app/streamlit_app.py` | screenshot **team action** | III |
| 27 | Bonus: automated claim-level citation verification (+3) | `validator.verify_claims` (embedding similarity; weakness shown in failure case 1) | `claims_supported` metric | V |
| 28 | Team brief: C1 Base LLM baseline, latency, OOD refusal, out-of-scope disclaimer | `pipeline.py` (`use_rag=False`), latency logging | `benchmark_scores.csv`, `latency.png` | VIII, Tables III-IV |
| 29 | Team brief: centralised YAML configs, seeds, logging, no credentials | `configs/`, `common/utils.py`, `.env.example` | code | - |
