# Evaluation methodology

## Benchmark (`data/evaluation/benchmark.json`, 43 questions)

| Category | n | Purpose |
|---|---|---|
| single-paper | 31 | factual / conceptual questions answerable from one paper (at least one per paper P1-P16) |
| comparison | 4 | need evidence from two papers (cross-paper synthesis) |
| insufficient evidence | 4 | in-domain (RISC-V, placement) but the answer is **not** in the corpus |
| out-of-domain | 4 | unrelated to the domain (geography, cooking, sport, health) |

**How questions were selected.** The authors read the papers' abstracts and key sections,
picked statements that a researcher would plausibly ask about (definitions, mechanisms,
reported numbers, taxonomies), and wrote one question per statement, covering all 16
papers and all five topics. Questions were drafted with AI assistance and checked against the PDFs.

**Reference evidence.** Each answerable question stores one verbatim *evidence quote* per
required paper plus a short reference answer that paraphrases only that quote, and 2-5
*key facts* (short strings that a correct answer must contain). Ground-truth chunk ids
are not hand-typed: `phase2_rag/evaluation/benchmark.py` finds the chunks that contain each
quote, so the benchmark stays valid if the chunk size changes (used by the ablation).
For the insufficient-evidence questions we checked by text search that the key entities
(OpenTitan, HiFive Unmatched, AlphaChip/TPU v5e, Ascalon) never appear in the corpus.

## Configurations

* **C1 Base LLM**: Qwen2.5-0.5B-Instruct, no retrieval, plain assistant prompt.
* **C2 Base RAG**: same model + retrieval + citation prompt + guardrails.
* **C3 LoRA RAG**: C2 with the LoRA adapter from Phase 3. Same retriever, prompt, k and thresholds.

Decoding is greedy (temperature 0) so runs are deterministic on the same hardware.

## Metrics (all automated; code in `phase2_rag/evaluation/metrics.py` and `run_benchmark.py`)

| Metric | Definition |
|---|---|
| Hit@k / Recall@k / MRR | chunk-level, over the 35 answerable questions; paper-level and section-level variants too |
| Answer rate / false refusal | share of answerable questions that got an answer instead of a refusal |
| Insufficient-evidence abstention | share of the 4 insufficient questions answered with the fallback |
| OOD refusal | share of the 4 out-of-domain questions refused |
| Key-fact recall | share of the question's key facts found (case-insensitive) in the answer. Proxy for technical correctness and completeness |
| ROUGE-L F1 | LCS F-measure between the answer (citations stripped) and the reference answer |
| Gold-evidence support | share of answer sentences entailed by the gold evidence chunks (NLI judge). Comparable across C1-C3 |
| Context faithfulness | share of answer sentences entailed by the retrieved passages (NLI judge). RAG configs only |
| Citation format compliance | answer has at least one valid id, no invalid id, and at least half of its sentences carry a citation |
| Citation validity | valid ids / all ids cited (ids that were not retrieved are invalid) |
| Citation paper / section precision | share of valid cited chunks that come from a gold paper / gold (paper, section) |
| Cross-paper conflation | single-paper question whose answer cites a non-gold paper |
| Latency | end-to-end seconds per question on the CPU |

The NLI judge is `cross-encoder/nli-deberta-v3-small`; a sentence counts as supported when
P(entailment) ≥ 0.5 against at least one premise passage.

## Manual scoring

Scoring in this repository is **automated only**. No human scores were produced by the
tool. `data/evaluation/manual_scoring_sheet.csv` is provided for the two team members to
score correctness and completeness (0-2 scale: 0 wrong or missing, 1 partially correct,
2 correct and complete) independently. Disagreements should be resolved by discussion
and the agreed score recorded; Cohen's kappa can be reported. Until that sheet is filled
in, the report only states automated metrics.

## Threshold and hyper-parameter choices

The similarity threshold (0.60) and top-k (4) were fixed before the benchmark was run, from a
handful of probe queries. The hybrid weight was first set to 0.7 a priori and then re-chosen as 0.3
on a separate development set of 200 questions generated for non-benchmark chunks
(`results/metrics/retrieval_dev_tuning.csv`), never on the benchmark. The chunk-size × retrieval-mode
ablation is reported as analysis; changing the defaults based on it would tune on the test
set, so any such change is listed explicitly in the report.
