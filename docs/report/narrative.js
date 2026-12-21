// Result-dependent prose for the IEEE report. Numbers are read from the result files;
// the wording was written after inspecting those results (run of 2026-12-15).
const fs = require("fs");
const path = require("path");
const ROOT = path.resolve(__dirname, "../..");
const J = (p) => JSON.parse(fs.readFileSync(path.join(ROOT, p), "utf8"));
const { fmt, pct } = require("./report_lib");

const B = Object.fromEntries(J("results/metrics/benchmark_scores.json").map(b => [b.config, b]));
const p1e = J("results/metrics/phase1_eval.json");
const lora = J("results/metrics/lora_training_summary.json");
const f2 = (x) => fmt(x, 2);
const nAns = 35;
const c3ref = Math.round(B.C3.false_refusal_rate * nAns);

exports.abstract =
  `We present the Silicon Research Copilot, a citation-grounded question-answering assistant over 16 full-text papers on RISC-V verification, machine learning for electronic design automation and hardware accelerators. Following the three project phases, we (1) implement encoder-only, decoder-only and encoder-decoder Transformers from scratch and train them on tasks drawn from the corpus, (2) build a retrieval-augmented generation pipeline with section-aware chunking, hybrid FAISS/BM25 retrieval, an out-of-domain gate, an insufficient-evidence fallback and automatic citation validation, and (3) fine-tune Qwen2.5-0.5B-Instruct with LoRA on a leakage-controlled dataset of cited answers, entirely on a CPU. On a 43-question benchmark, retrieval raises key-fact recall from ${f2(B.C1.key_fact_recall)} (base model) to ${f2(B.C2.key_fact_recall)} and refuses all out-of-domain questions. The LoRA model improves citation-format compliance from ${f2(B.C2.format_compliance)} to ${f2(B.C3.format_compliance)} and abstains on ${pct(B.C3.insufficient_abstention_rate, 0)} of unanswerable questions, but it also refuses ${c3ref} of ${nAns} answerable questions, lowering overall correctness. We analyse these trade-offs and the remaining failure modes.`;

exports.phase1 =
  `The encoder reaches ${pct(p1e.encoder_only.accuracy)} validation accuracy (macro-F1 ${f2(p1e.encoder_only.macro_f1)}) against a majority-class baseline of ${pct(p1e.encoder_only.majority_class_baseline)}; 11 of its 24 errors confuse the closely related EDA and placement topics. The decoder's validation perplexity of ${p1e.decoder_only.val_perplexity.toFixed(0)} is far below the uniform baseline (${p1e.decoder_only.uniform_baseline_perplexity}), but with about 1.1M parameters and 1.1k training windows its samples are only locally fluent and contain many <unk> tokens. The encoder-decoder produces related or generic headings (e.g. "energy-efficient dataflow: row stationary" for a dataflow-comparison paragraph, or "conclusion"), and its exact match of ${pct(p1e.encoder_decoder.exact_match)} shows that heading generation from one paragraph is hard at this scale; validation loss rises after about epoch 15, so the best checkpoint is used. These models validate the mechanics, not production quality, which is why Phases 2-3 use a pretrained model.`;

exports.phase3 =
  `Validation loss on answer tokens fell from ${fmt(lora.initial_val_loss)} for the base model to ${fmt(lora.final_val_loss)}, while training loss fluctuates with the single-example micro-batches. The 8.3 MB adapter is saved separately and reloaded on top of the frozen base model at inference. Lower validation loss only means the model imitates the training targets better; its effect on question answering is measured in Section VIII.`;

exports.retrieval =
  `BM25 is much stronger than dense retrieval on these technical questions, because exact terms such as "RVVI", "HPWL" or "row stationary" carry most of the signal, and hybrid fusion gives the best Hit@3 and MRR at 900 and 1,400 characters (at 500 characters it ties with BM25). Paper-level recall@5 is near 1 for all modes, so the right paper is almost always found and errors are about the right paragraph. Larger 1,400-character chunks raise hybrid Hit@3 to 0.80, but we keep the a-priori 900 characters to avoid tuning on the test set. The max-dense score separates out-of-domain questions (mean 0.51) well from answerable ones (0.82), but in-domain questions without an answer score 0.66-0.70, above the 0.60 threshold, so the system relies on the LLM to abstain for them.`;

exports.benchRows = (B) => {
  const r = (label, k, n = 2) => [label, ...["C1", "C2", "C3"].map(c => fmt(B[c][k], n))];
  return [
    r("answer rate (answerable)", "answer_rate_answerable"),
    r("key-fact recall", "key_fact_recall"),
    r("ROUGE-L F1", "rougeL_f"),
    r("gold-evidence support (NLI)", "gold_support"),
    r("context faithfulness (NLI)", "faithfulness"),
    r("citation format compliance", "format_compliance"),
    r("citation validity", "citation_validity"),
    r("citation paper precision", "citation_gold_paper_precision"),
    r("citation section precision", "citation_gold_section_precision"),
    r("cross-paper conflation", "cross_paper_conflation_rate"),
    r("abstention, insufficient (n=4)", "insufficient_abstention_rate"),
    r("refusal, out-of-domain (n=4)", "ood_refusal_rate"),
    r("mean latency (s)", "latency_mean_s", 1),
  ];
};

exports.generation =
  `Table IV and Fig. 5 show three findings. First, retrieval is what makes the small model useful: without it, C1 answers every question fluently but recovers only ${pct(B.C1.key_fact_recall, 0)} of key facts and its answers are almost never entailed by the gold evidence (${f2(B.C1.gold_support)}); with retrieval, C2 recovers ${pct(B.C2.key_fact_recall, 0)}. Second, the guardrails work for clearly off-topic questions (all four refused before generation) but not for in-domain questions whose answer is absent: C2 answered all four, and in two cases invented numbers (Section IX). Third, LoRA changed behaviour in the intended direction and too far: C3 never cites an invalid passage, never mixes papers, follows the citation format in ${pct(B.C3.format_compliance, 0)} of answers and abstains on 3 of 4 unanswerable questions, but it refuses ${c3ref} of ${nAns} answerable questions, and the answers it gives are single copied sentences. Its key-fact recall therefore drops to ${f2(B.C3.key_fact_recall)}. On the 15 questions both C2 and C3 answered, key-fact recall is 0.20 for C3 vs. 0.48 for C2. NLI faithfulness is low for every configuration (${f2(B.C2.faithfulness)} for C2) because the strict judge requires entailment of every sentence, and the 0.5B model often adds unsupported connecting sentences. Overall, C2 is the best configuration in our runs and is the default in the demo.`;

exports.latency =
  `Mean end-to-end latency on 4 CPU cores is ${B.C1.latency_mean_s.toFixed(1)} s for C1 and ${B.C2.latency_mean_s.toFixed(1)} s for C2. Retrieval takes under 0.1 s, so the cost is almost entirely generation. C3 is faster (${B.C3.latency_mean_s.toFixed(1)} s) only because it produces short answers or refusals. Gated refusals return in milliseconds.`;

exports.failures = [
  `**Case 1: a hallucinated number with a valid citation (C2).** For "What is the retail price of the SiFive HiFive Unmatched board?" (not in the corpus), the max-dense score of 0.70 passed the gate. The model copied a passage header and added "priced at approximately $1,000". The cited chunk exists, so citation validity was 1.0, and the embedding-based claim check scored the sentence 0.75 and accepted it: embedding similarity measures topic, not truth. *Component:* gate, generator and claim verifier. *Fix:* verify each sentence with the NLI model against its cited chunk and flag numbers absent from the evidence.`,
  `**Case 2: LoRA over-abstention (C3).** For "What is the RISC-V Verification Interface (RVVI)?", the gold chunk was retrieved at rank 1 (cosine 0.89), yet C3 output INSUFFICIENT_EVIDENCE. In 16 of its ${c3ref} refusals of answerable questions, a gold chunk was in the top 4. About 21% of the training targets were abstentions whose contexts were still on-topic hard negatives, so the model learned to abstain whenever no passage matched almost verbatim. *Component:* Phase-3 data design. *Fix:* fewer, more clearly irrelevant abstention examples, longer multi-sentence targets, and checkpoint selection by answer rate on a validation set rather than by loss alone.`,
  `**Case 3: a correct answer discarded by the parser (C2).** For the same RVVI question, the base model gave a correct, cited definition and then appended "[Insufficient Evidence]". Our pipeline treats any occurrence of the abstention phrase as a refusal, so the correct answer was replaced by the fallback. *Component:* post-processing. *Fix:* treat an output as a refusal only when the token is the whole answer. Because this was found on the benchmark, we report the unfixed run. A further retrieval miss caused cross-paper conflation: for the RL-placement reward question, the gold chunk was not retrieved and the model answered from a survey's description of the same work (C2 conflation rate ${f2(B.C2.cross_paper_conflation_rate)}).`,
];

exports.limitations = [
  "The 0.5B generator is a weak reader; a 1.5B-3B model would likely help but did not fit our CPU time budget for the three-way benchmark.",
  "The benchmark has 43 questions written by us, with only four questions in each refusal category, so differences of one or two questions are not significant. All scores are automatic proxies; the manual 0-2 scoring sheet is provided but has not been filled in.",
  "LoRA was trained for one epoch on CPU in fp32. The 4-bit QLoRA GPU path is implemented in a Colab notebook but was not run, and no hyper-parameter search was done.",
  "The SFT questions were generated by the same base model and the targets are extractive. A 62-example validation split was checked automatically and is exported for manual review.",
  "Section detection relies on font heuristics, and tables, figures and equations in the PDFs are not parsed.",
];

exports.conclusion =
  `We built and evaluated an end-to-end, CPU-only literature copilot that combines from-scratch Transformer implementations, a citation-enforcing RAG pipeline and a LoRA-adapted generator. Retrieval with metadata-based citations is the decisive component: it roughly triples key-fact recall over the base model and makes every displayed citation traceable to a real page and section. LoRA fine-tuning taught the small model the citation format and how to abstain, but our training mix made it over-cautious, a trade-off that validation loss alone did not reveal. Future work: rebalance the Phase-3 dataset, add NLI-based claim verification at inference, use a larger generator and fill in the human evaluation.`;

exports.contrib =
  "Both authors designed the system and wrote this report. As planned for the code walkthrough, Rehmat Ali is responsible for presenting Phase 1 and Phase 3, and Sajjad Akbar Khan for Phase 2, integration and evaluation.";
