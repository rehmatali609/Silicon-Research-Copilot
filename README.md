# Silicon Research Copilot

**An AI-assisted research framework for RISC-V verification, machine-learning-driven EDA and hardware accelerator design**

DS462 Generative AI with Large Language Models, semester project.
Rehmat Ali (2023609) and Sajjad Akbar Khan (2023634), Department of Computer Engineering,
GIK Institute of Engineering Sciences and Technology.

> The Copilot is a *literature assistant*. It answers questions from 16 research papers and cites
> them. It does **not** run processor verification, chip placement, routing or any RTL-to-GDSII tool.

---

## 1. What the project does

| Phase | What we built | Where |
|------|----------------|-------|
| 1. Transformers from scratch | Encoder-only (topic classifier), decoder-only (causal LM) and encoder-decoder (heading generator), written in PyTorch with our own attention, masks, positional encodings and tokenizer | `phase1_transformers/` |
| 2. RAG pipeline | PDF ingestion with page and section metadata, section-aware chunking, bge-small embeddings, FAISS + BM25 hybrid retrieval, similarity threshold fallback, citation prompting, citation validation and claim-level verification | `phase2_rag/` |
| 3. LoRA / QLoRA | Leakage-controlled instruction dataset of cited answers, LoRA fine-tuning of Qwen2.5-0.5B-Instruct, adapter saving and reloading, Colab QLoRA notebook | `phase3_peft/` |
| Integration | One `Copilot` class used by the CLI (`main.py`), the Streamlit app and the benchmark | `phase2_rag/pipeline.py`, `app/` |
| Evaluation | 43-question benchmark comparing C1 (base LLM), C2 (base + RAG) and C3 (LoRA + RAG) | `phase2_rag/evaluation/`, `results/` |

The numbers obtained in our runs are in `results/metrics/` and summarised in
`docs/verification_report.md` and the IEEE report.

## 2. Architecture

![architecture](results/figures/architecture.png)

Query flow: **user query → out-of-domain gate → hybrid retrieval (top-k) → evidence threshold →
grounded prompt with passage ids → Qwen2.5-0.5B-Instruct (optionally + LoRA adapter) → citation
validator (removes ids that were not retrieved) → claim verifier → answer rendered as
`[PaperID, Section, p.N]` + evidence list + log record.**

Page numbers and sections in citations come from the stored chunk metadata, never from the
LLM, so they cannot be invented.

## 3. Directory structure

```
Silicon_Research_Copilot/
├── main.py                      # single CLI entry point
├── configs/                     # ALL hyper-parameters (phase1, rag, peft, eval)
├── common/                      # config loader, logging, seeding, JSON helpers
├── phase1_transformers/
│   ├── models/                  # attention.py, masks.py, positional.py, layers.py,
│   │                            # encoder_only.py, decoder_only.py, encoder_decoder.py
│   ├── tokenization.py          # from-scratch word-level tokenizer
│   ├── data.py                  # toy datasets built from the corpus
│   ├── training/train.py        # training + sanity checks + loss curves
│   └── tests/                   # 15 unit tests (masks, shapes, backprop, generation ...)
├── phase2_rag/
│   ├── ingestion/               # pdf_loader.py (PyMuPDF, sections, pages), ingest.py
│   ├── chunking/chunker.py      # section-aware chunking with overlap
│   ├── embeddings/embedder.py   # sentence-transformers wrapper
│   ├── retrieval/               # vector_store.py (FAISS), retriever.py (dense/BM25/hybrid + threshold)
│   ├── generation/              # prompts.py (citation prompt), llm.py (HF model + LoRA)
│   ├── citation_validation/     # validator.py (validation, rendering, claim verification)
│   ├── evaluation/              # benchmark, metrics, retrieval eval/ablation, C1/C2/C3 runner
│   ├── pipeline.py              # the integrated Copilot
│   └── tests/
├── phase3_peft/
│   ├── dataset/build_dataset.py # instruction data (300-800 examples, no benchmark leakage)
│   ├── training/train_lora.py   # LoRA (CPU fp32) / QLoRA (GPU 4-bit)
│   ├── notebooks/colab_qlora.ipynb
│   └── tests/
├── app/streamlit_app.py         # demo UI
├── data/
│   ├── documents/               # corpus_manifest.yaml (+ put the PDFs in pdfs/)
│   ├── processed/               # chunks, FAISS index, SFT data (regenerable)
│   └── evaluation/benchmark.json
├── results/{metrics,figures,logs,phase1,phase3}
├── scripts/                     # make_benchmark.py, make_figures.py, run_all scripts
├── tests/test_integration.py
└── docs/                        # compliance matrix, methodology, test report, video scripts ...
```

## 4. Requirements

* Python 3.10 to 3.13 (tested with 3.13).
* No GPU needed. Everything in this repository was run on a 4-core CPU with 16 GB RAM.
* About 3 GB of disk for the models (downloaded automatically on first use):
  `Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0), `BAAI/bge-small-en-v1.5` (MIT),
  `cross-encoder/nli-deberta-v3-small` (Apache-2.0, used only for evaluation).
* Tested environment: torch 2.15.0 (CPU), transformers 5.27.1, peft 0.22.0, sentence-transformers 6.3.0,
  faiss-cpu 1.16.1, pymupdf 2.2, pandas 3.0.5, streamlit 1.68.0.

## 5. Installation (Windows PowerShell)

```powershell
cd Silicon_Research_Copilot
py -3.12 -m venv .venv            # or: python -m venv .venv
.\.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu   # small CPU-only build
pip install -r requirements.txt
```

Linux / macOS / Colab:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## 6. Dataset preparation

Copy the 16 PDFs into `data/documents/pdfs/` with the names given in
`data/documents/corpus_manifest.yaml` (see `data/documents/README.md`). Then:

```powershell
python main.py ingest        # -> data/processed/chunks.jsonl (1,389 chunks), results/metrics/ingestion_stats.json
python main.py build-index   # -> data/processed/index/ (FAISS + metadata)
```

## 7. Phase 1: Transformers from scratch

```powershell
python main.py train-phase1 --variant all --smoke   # 1-epoch pipeline check (~20 s)
python main.py train-phase1 --variant all           # full runs (~20-30 min on CPU)
```

Outputs: `results/phase1/<variant>/{history,summary,sanity_checks}.json`,
`results/figures/phase1_*_loss.png`, `results/metrics/phase1_summary.json`.

## 8. Phase 2: RAG

```powershell
python main.py ask "What reward does the RL chip placement agent receive?"
python main.py ask "Who won the 2018 FIFA World Cup?"          # out-of-domain refusal
python main.py ask "..." --json                                  # full record (evidence, scores, citations)
python main.py eval-retrieval --ablation                          # Recall@k / MRR, chunk-size x mode ablation
```

## 9. Phase 3: LoRA / QLoRA

```powershell
python main.py build-sft                  # LLM-assisted, extractive, leakage-controlled dataset
python main.py train-lora --smoke         # 4 optimizer steps (pipeline check)
python main.py train-lora                 # full CPU LoRA run (about 1 hour on 4 cores)
python main.py ask "..." --adapter results/phase3/adapter
```

GPU / QLoRA: open `phase3_peft/notebooks/colab_qlora.ipynb` in Google Colab (T4) and run all
cells; it calls `python main.py train-lora --mode qlora_4bit_gpu` (4-bit NF4 + LoRA).

## 10. Integrated system

```powershell
python main.py chat                                      # interactive CLI
streamlit run app/streamlit_app.py                       # web UI (choose C2 or C3, top-k)
```

## 11. Tests

```powershell
pytest -m "not slow" -q      # fast unit tests (no model downloads)
pytest -q                    # everything, including model-loading integration tests (37 tests)
```

## 12. Evaluation and figures

```powershell
python main.py benchmark --configs C1 C2 C3    # generation is cached and resumable
python main.py benchmark --score-only          # re-score cached generations
python main.py figures                         # rebuild every chart from result files
```

Main result files: `results/metrics/benchmark_scores.{csv,json}`,
`benchmark_per_question.csv`, `generations_C*.jsonl`, `retrieval_ablation.csv`,
`lora_training_summary.json`, `phase1_summary.json`, `failure_cases.md`.

## 13. Hardware notes and Colab alternative

The default configuration is chosen to run on a laptop CPU. The handout suggests a GPU for
Phase 3; we ran LoRA on CPU (fp32) and provide the Colab notebook for the 4-bit QLoRA GPU run.
To use a larger model (e.g. Qwen2.5-1.5B-Instruct), change `generation.model_name`
(`configs/rag.yaml`) and `base_model` (`configs/peft.yaml`) together and retrain the adapter.

## 14. Results at a glance (from our run, CPU only)

All numbers below are copied from files in `results/metrics/`; nothing was typed by hand.

| Item | Result |
|---|---|
| Phase 1 encoder (topic classification) | val accuracy 0.910, macro-F1 0.866 (majority baseline 0.526) |
| Phase 1 decoder (causal LM) | val perplexity 149.6 (uniform baseline 5,497) |
| Phase 1 encoder-decoder (section heading) | val exact match 0.108, token-F1 0.165 |
| Retrieval, hybrid, 900-char chunks (35 answerable questions) | Hit@3 0.71, Hit@5 0.83, paper recall@5 0.99, MRR 0.61 |
| LoRA (r=16, 0.44% trainable, 57 steps, 73 min CPU) | val loss 1.047 -> 0.508 |

| Benchmark (43 questions) | C1 base | C2 RAG | C3 LoRA+RAG |
|---|---|---|---|
| Answer rate on answerable questions | 1.00 | 0.97 | 0.43 |
| Key-fact recall | 0.15 | 0.45 | 0.08 |
| Citation format compliance | n/a | 0.50 | 0.80 |
| Abstention on insufficient-evidence questions | 0.00 | 0.00 | 0.75 |
| Out-of-domain refusal | 0.00 | 1.00 | 1.00 |
| Mean latency (s) | 7.4 | 7.9 | 3.7 |

**Reading the table honestly:** RAG (C2) triples key-fact recall over the base model. LoRA (C3)
makes citations cleaner and learns to abstain, but it over-abstains (it refused 20 of 35
answerable questions), so its overall correctness is lower than C2. C2 is therefore the default in the
Streamlit app. See `results/metrics/failure_cases.md`.

## 15. Known limitations

See `docs/verification_report.md` (Limitations). In short:
- a 0.5B model is a weak reader and sometimes invents numbers even with a valid citation;
- the LoRA adapter over-abstains (dataset design issue, explained in `failure_cases.md`);
- automated metrics (key-fact recall, ROUGE-L, NLI faithfulness) are proxies, and the manual
  scoring sheet `data/evaluation/manual_scoring_sheet.csv` is left for the team to fill in;
- the 0.60 threshold and top-k 4 were fixed a priori, and the hybrid weight 0.3 was chosen on a separate
  development set built from the Phase-3 questions (not on the benchmark), but the benchmark is small (43 questions);
- the evidence threshold cannot separate in-domain questions that have no answer from answerable ones;
- PDF section detection is heuristic, and the Phase 1 models are toy-scale by design;
- the QLoRA (GPU) path is provided as a Colab notebook but was not run by us.

## 16. Reproducibility notes

- Seeds are fixed (42), decoding is greedy, and every run writes its log to `results/logs/`.
- After the first download you can work offline: set `HF_HOME` to the model cache and `HF_HUB_OFFLINE=1` (see `.env.example`).
- The PDFs, the extracted chunk files (`data/processed/chunks*.jsonl`), the FAISS index, the Phase 1 `model.pt` checkpoints and the base-model tokenizer copy are not included (copyright and size); rebuild them with sections 6-9. The LoRA adapter weights (8.7 MB) are included in `results/phase3/adapter/`.
