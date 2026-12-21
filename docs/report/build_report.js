// Builds Silicon_Research_Copilot_IEEE_Report.docx from the result files.
// Every number in the report is read from results/*.json|csv produced by the runs.
//   node docs/report/build_report.js
const fs = require("fs");
const path = require("path");
const L = require("./report_lib");
const { d, run, P, H1, H2, bullet, figure, table, equation, M, frac, sub, sup, sqrt, fmt, pct } = L;
const { Document, Packer, Paragraph, AlignmentType, SectionType, LevelFormat } = d;
const ROOT = path.resolve(__dirname, "../..");
const J = (p) => JSON.parse(fs.readFileSync(path.join(ROOT, p), "utf8"));
const CSV = (p) => { const [h, ...r] = fs.readFileSync(path.join(ROOT, p), "utf8").trim().split(/\r?\n/);
  const H = h.split(","); return r.map(l => Object.fromEntries(l.split(",").map((v, i) => [H[i], isNaN(+v) || v === "" ? v : +v]))); };
const FIG = (f) => path.join(ROOT, "results/figures", f);
const NARR = require("./narrative.js");   // result-dependent prose, written after reading the results

const ing = J("results/metrics/ingestion_stats.json");
const p1 = J("results/metrics/phase1_summary.json");
const p1e = J("results/metrics/phase1_eval.json");
const sft = J("results/metrics/sft_dataset_stats.json");
const lora = J("results/metrics/lora_training_summary.json");
const dev = J("results/metrics/retrieval_dev_tuning.json");
const abl = CSV("results/metrics/retrieval_ablation.csv");
const bench = J("results/metrics/benchmark_scores.json");
const B = Object.fromEntries(bench.map(b => [b.config, b]));
const rag = { chunk: 900, overlap: 150, k: 4, thr: 0.6, alpha: 0.3 };  // values of configs/rag.yaml used for the reported run
const nPages = ing.papers.reduce((a, p) => a + (p.pages || 0), 0);
const absRow = (cs, mode) => abl.find(r => r.chunk_size === cs && r.mode === mode);

const body = [];
const add = (...x) => x.flat().forEach(e => body.push(e));

// ---------------- Abstract -----------------
const abstract = new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 80, line: 220 }, children: [
  run("Abstract", { bold: true, italics: true, size: 18 }), run("—" + NARR.abstract, { bold: true, size: 18 })] });
const indexTerms = new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 120, line: 220 }, children: [
  run("Index Terms", { bold: true, italics: true, size: 18 }),
  run("—Retrieval-augmented generation, transformers, LoRA, parameter-efficient fine-tuning, citation verification, RISC-V, electronic design automation, hardware accelerators.", { bold: true, size: 18 })] });

// ---------------- I. Introduction -----------------
add(H1("Introduction"),
  P("Research in processor design now spans several fast-moving literatures: RISC-V instruction-set extensions and their verification, machine learning (ML) for electronic design automation (EDA) and VLSI placement, and domain-specific hardware accelerators for deep neural networks (DNNs). A student or engineer who asks a question across these areas needs an answer that is short, technically precise and traceable to the paper, section and page it came from. General-purpose large language models (LLMs) answer fluently but can state unsupported facts, and small open-weights models that fit on a laptop are weaker still."),
  P("This project builds the *Silicon Research Copilot*, a literature assistant over 16 full-text papers in this domain, and follows the three phases of the DS462 handout: (1) three minimal Transformers implemented from scratch, (2) a retrieval-augmented generation (RAG) pipeline with citation enforcement and an insufficient-evidence fallback, and (3) LoRA fine-tuning of Qwen2.5-0.5B-Instruct to improve grounded, cited answering. Our contributions are:"),
  bullet("a reproducible, CPU-only pipeline in which every page and section shown in a citation is taken from stored chunk metadata, so the LLM cannot invent them;"),
  bullet("hybrid BM25 + dense retrieval, an out-of-domain gate, a similarity-threshold fallback and automated claim-level citation verification;"),
  bullet("a leakage-controlled, extractive instruction dataset of " + sft.total + " examples and a LoRA adapter trained on it;"),
  bullet("a 43-question benchmark comparing a base LLM (C1), base RAG (C2) and LoRA RAG (C3), with an honest failure analysis."),
  P("The Copilot summarises literature only. It does not run processor verification, placement, routing or any RTL-to-GDSII step."));

// ---------------- II. Background -----------------
add(H1("Background and Related Work"),
  P("**Transformers.** The Transformer [1] replaces recurrence with scaled dot-product multi-head attention; encoder-only, decoder-only and encoder-decoder variants underlie BERT-, GPT- and T5-style models. Our implementation follows the original equations and uses the pre-LayerNorm residual arrangement that trains more stably at small scale [2]; the Annotated Transformer [3] was used as a reading aid."),
  P("**RAG and PEFT.** RAG conditions generation on passages retrieved from an external corpus [4]; recent surveys review its design space and its structured variants [5]. Low-rank adaptation (LoRA) freezes the pretrained weights and learns a low-rank update [6]; QLoRA adds 4-bit NF4 quantisation of the frozen base [7]. Broader reviews of parameter-efficient fine-tuning and of LoRA variants are given in [8], [9]."),
  P("**Domain corpus.** The knowledge base covers RISC-V ISA extensions [10] and processor verification [11]; ML for EDA [12], routing [13] and placement and routing [14]; VLSI placement surveys [15], [16], RL-based macro placement [17] and GPU-accelerated analytical placement with DREAMPlace [18]; the OpenROAD tool chain [19]; and hardware/DNN accelerators [20]-[22], including the Eyeriss row-stationary dataflow [23], the Timeloop evaluation infrastructure [24] and FPGA-assisted design-space exploration with Quickloop [25]."));

// ---------------- III. Architecture -----------------
add(H1("System Architecture"),
  P("Fig. 1 shows the integrated system. Offline, PDFs are parsed into blocks with page and section labels, packed into section-aware chunks, embedded with bge-small-en-v1.5 [26] and stored in a FAISS inner-product index [27] alongside a BM25 index [28]. Online, a query first passes an out-of-domain gate, then hybrid retrieval returns the top-" + rag.k + " chunks; if the best dense cosine is below the threshold, the system returns the insufficient-evidence message without calling the LLM. Otherwise a grounded prompt lists the passages with their ids, Qwen2.5-0.5B-Instruct [29] (optionally with the LoRA adapter) generates the answer, and the citation validator removes any id that was not retrieved, renders the remaining ids as [PaperID, Section, p.N] and checks each sentence against its cited evidence."),
  figure(FIG("architecture.png"), "Silicon Research Copilot architecture. Blue: offline indexing; red: online pipeline and guardrails; orange: LLM and Phase-3 LoRA adapter; green: outputs and evaluation.", 320),
  P("Phase 1 is a separate learning exercise on the same corpus: the from-scratch models are not used to answer questions, but they implement the same attention, masking and decoding mechanisms that the pretrained Qwen model uses inside the online pipeline."));

// ---------------- IV. Phase 1 -----------------
const e1 = p1.encoder_only, e2 = p1.decoder_only, e3 = p1.encoder_decoder;
add(H1("Phase 1: Transformer Foundations"),
  H2("Architecture and Masks"),
  P("All three models are written in PyTorch without nn.Transformer. Token embeddings are scaled by the square root of the model width and added to sinusoidal (encoder, encoder-decoder) or learned (decoder) positional encodings. Attention for queries Q, keys K and values V with per-head width d_k is", { keepNext: true }),
  equation([M("Attn(Q,K,V)=softmax"), new d.MathRoundBrackets({ children: [frac([M("Q"), sup([M("K")], [M("T")])], [sqrt([sub([M("d")], [M("k")])])]), M("+B")] }), M("V,")]),
  P("where the bias B is 0 for allowed and −∞ for masked positions. The *padding mask* (shape B×1×1×T) hides <pad> keys; the *causal mask* (1×1×T×T, lower-triangular) stops position i attending to j > i; the decoder self-attention uses their conjunction. H = 4 heads are computed in parallel and concatenated, MultiHead = Concat(head_1..head_H)W_O. Each block applies x ← x + MHA(LN(x)) and x ← x + FFN(LN(x)) with FFN(x) = W_2 GELU(W_1 x); the encoder-decoder block adds cross-attention whose keys and values are the encoder memory with the source padding mask. Unit tests check that changing a future token leaves earlier decoder outputs unchanged, that padding does not change the encoder's <cls> output, that attention weights on padded keys are exactly zero, and that each model can over-fit a tiny batch."),
  H2("Tasks, Data and Training"),
  P("Following the Track-1 toy tasks, all data come from the corpus paragraphs (reference lists removed), split 85/15 at paragraph level with a fixed seed and a word-level tokenizer fitted on the training split only: the encoder classifies a paragraph into one of five topics (label = topic of its source paper), the decoder is a next-token language model, and the encoder-decoder generates the heading of the section a paragraph belongs to, a one-line TL;DR proxy. Table I lists the settings, which respect the handout limits."),
  table("Phase-1 configuration and results (CPU)", ["", "Encoder", "Decoder", "Enc-Dec"], [
    ["d_model / layers / heads", "128/2/4", "128/2/4", "128/2/4"],
    ["max length (src/tgt)", "128", "128", "128/32"],
    ["parameters", (e1.parameters/1e6).toFixed(2)+"M", (e2.parameters/1e6).toFixed(2)+"M", (e3.parameters/1e6).toFixed(2)+"M"],
    ["train / val examples", `${e1.dataset.train_examples}/${e1.dataset.val_examples}`, `${e2.dataset.train_examples}/${e2.dataset.val_examples}*`, `${e3.dataset.train_examples}/${e3.dataset.val_examples}`],
    ["epochs / batch / lr", `${e1.epochs}/${e1.batch_size}/5e-4`, `${e2.epochs}/${e2.batch_size}/5e-4`, `${e3.epochs}/${e3.batch_size}/5e-4`],
    ["train time (s)", e1.train_seconds.toFixed(0), e2.train_seconds.toFixed(0), e3.train_seconds.toFixed(0)],
    ["final train / best val loss", `${fmt(e1.final_train_loss,2)} / ${fmt(e1.best_val_loss,2)}`, `${fmt(e2.final_train_loss,2)} / ${fmt(e2.best_val_loss,2)}`, `${fmt(e3.final_train_loss,2)} / ${fmt(e3.best_val_loss,2)}`],
    ["validation metric", `acc ${pct(p1e.encoder_only.accuracy)}, macro-F1 ${fmt(p1e.encoder_only.macro_f1,2)}`, `ppl ${p1e.decoder_only.val_perplexity.toFixed(0)}`, `EM ${pct(p1e.encoder_decoder.exact_match)}, F1 ${fmt(p1e.encoder_decoder.token_f1,2)}`],
  ], [1700, 1100, 1000, 1096]),
  P("*Decoder examples are 129-token windows. AdamW, cosine schedule with 5% warm-up and gradient clipping at 1.0 were used throughout.", { size: 16, noIndent: true }),
  figure(FIG("phase1_loss_curves.png"), "Measured training and validation loss of the three from-scratch models.", 330),
  P(NARR.phase1));

// ---------------- V. Phase 2 -----------------
const d900h = absRow(900, "hybrid"), d900d = absRow(900, "dense"), d900b = absRow(900, "bm25");
add(H1("Phase 2: Retrieval-Augmented Generation"),
  H2("Corpus, Ingestion and Chunking"),
  P(`The corpus has 16 full-text papers (${nPages} pages; Section II). Two records were first planned as abstract-only; their full texts (Eyeriss, Timeloop) were later supplied and are ingested as full text. Abstract-only records remain supported and are cited as "abstract" rather than with a page. Duplicates among the uploaded files (journal vs. arXiv versions, re-downloads) and five off-topic papers were excluded, as recorded in the corpus manifest. PyMuPDF extracts text per page; ligatures, line-end hyphenation and repeated running headers are removed, and a font-aware detector (bold or larger short lines that look like numbered or known headings) assigns each block a section. ${ing.papers.reduce((a,p)=>a+(p.reference_blocks_dropped||0),0)} bibliography blocks are dropped. Chunks are packed sentence-by-sentence up to ${rag.chunk} characters with ${rag.overlap} characters of overlap and never cross a section boundary, giving ${ing.total_chunks} chunks, each storing paper id, title, file name, section, start and end page, evidence type and bibliographic fields.`),
  H2("Retrieval and Guardrails"),
  P(`Dense scores are cosine similarities between bge-small query and passage embeddings (exact FAISS search); BM25 scores use Okapi BM25 on section title plus text. In hybrid mode both are min-max normalised over a candidate pool and fused as s = α s_dense + (1−α) s_bm25. The weight α = ${rag.alpha} was chosen on a development set of ${dev.best.n_dev} generated questions about non-benchmark chunks (best Hit@3 ${pct(dev.best["hit@3"])}), not on the benchmark. Two gates protect generation: an out-of-domain gate that compares the query with ten short domain descriptions, and an evidence gate that returns the fallback when the top dense cosine is below ${rag.thr}. The threshold uses the raw cosine because it is comparable across queries, whereas fused scores are relative.`),
  H2("Grounded Prompting and Citation Validation"),
  P("The system prompt instructs the model to use only the listed passages, to end every sentence with the id of its supporting passage (e.g. [P6_C001]), and to output a fixed INSUFFICIENT_EVIDENCE token otherwise. Chunk ids are short and copyable, which suits a 0.5B model. The validator then (i) extracts ids, including malformed variants, (ii) deletes ids that were not retrieved for this question, (iii) renders valid ids as [PaperID, Section, p.N] from metadata and (iv) marks each sentence as supported if its embedding has cosine ≥ 0.55 with a cited chunk. Answers without any valid citation are shown with an explicit warning."));

// ---------------- VI. Phase 3 -----------------
add(H1("Phase 3: LoRA Adaptation"),
  H2("Instruction Dataset"),
  P(`Pretrained small models rarely follow the citation format (Section VIII). We built ${sft.total} examples of the form (question + retrieved passages) → cited answer, in four types: ${sft.by_kind.answerable} answerable, ${sft.by_kind.multi_chunk} two-passage, ${sft.by_kind.insufficient} insufficient-evidence and ${sft.by_kind.out_of_domain} out-of-domain. For an anchor chunk, the base model writes one question about a selected sentence; the target answer is that sentence (or two) *copied verbatim* and followed by the anchor id, so no unsupported fact can enter training. Context is the anchor plus hard negatives from the real retriever, shuffled. For insufficient-evidence examples every passage from the anchor's paper is removed and the target is the abstain token. To prevent leakage, the ${sft.banned_benchmark_chunks} benchmark gold chunks and their neighbours are never used as anchors and generated questions with cosine ≥ 0.85 to any benchmark question are discarded. An automatic check confirmed every target; a ${sft.val}-example validation split is exported for the team's manual verification.`),
  H2("LoRA Configuration and Training"),
  P("For a frozen weight W, LoRA learns", { keepNext: true }),
  equation([sub([M("W")], [M("eff")]), M("=W+"), frac([M("α")], [M("r")]), M("BA,  B∈"), sup([M("R")], [M("d×r")]), M(", A∈"), sup([M("R")], [M("r×k")])]),
  P(`with B initialised to zero, so training starts at the base model. Loss is computed on answer tokens only (prompt tokens masked with −100). No GPU was available in our environment, so we trained fp32 LoRA on a ${lora.hardware.cpu_count}-core CPU; the same script runs 4-bit NF4 QLoRA on a Colab T4 (notebook provided) but that run is not reported here. Table II gives the logged configuration.`),
  table("LoRA hyper-parameters (from the training log)", ["Setting", "Value"], [
    ["base model", "Qwen2.5-0.5B-Instruct"], ["method", lora.method],
    ["rank r / alpha / dropout", `${lora.lora_r} / ${lora.lora_alpha} / ${lora.lora_dropout}`],
    ["target modules", lora.target_modules.join(", ")],
    ["trainable parameters", `${(lora.trainable_params/1e6).toFixed(2)}M of ${(lora.total_params/1e6).toFixed(1)}M (${lora.trainable_pct.toFixed(2)}%)`],
    ["lr / batch x accumulation", `${lora.learning_rate} / ${lora.batch_size} x ${lora.gradient_accumulation_steps}`],
    ["epochs / steps / max length", `${lora.epochs} / ${lora.optimizer_steps} / ${lora.max_seq_len}`],
    ["train / val examples", `${lora.train_examples} / ${lora.val_examples}`],
    ["val loss before / after", `${fmt(lora.initial_val_loss)} / ${fmt(lora.final_val_loss)}`],
    ["training time", `${(lora.train_seconds/60).toFixed(0)} min (CPU, fp32)`],
  ], [2000, 2896]),
  figure(FIG("phase3_lora_loss.png"), "LoRA training loss per optimizer step and validation loss on the held-out split.", 250),
  P(NARR.phase3));

// ---------------- VII. Experimental setup -----------------
add(H1("Experimental Setup"),
  P(`All runs used one Linux machine with ${lora.hardware.cpu_count} CPU cores, 16 GB RAM, no GPU, Python ${lora.hardware.python} and PyTorch ${lora.hardware.torch}, with fixed seeds and greedy decoding. The benchmark has 43 questions: 31 single-paper questions covering all 16 papers, 4 cross-paper comparisons, 4 in-domain questions whose answer is not in the corpus (checked by text search) and 4 out-of-domain questions. Each answerable question stores verbatim evidence quotes, from which gold chunks are resolved automatically, a reference answer and 2-5 key facts. C1 is Qwen2.5-0.5B-Instruct without retrieval, C2 adds the RAG pipeline and C3 adds the LoRA adapter, with identical retrieval, prompt and thresholds.`),
  P("Scoring is automated: chunk-level Hit@k, Recall@k and MRR, plus paper- and section-level variants; key-fact recall as a proxy for correctness and completeness; ROUGE-L F1 [30] against the reference; and sentence-level faithfulness judged by an NLI cross-encoder (DeBERTa-v3-small [31]) against the retrieved passages and, for all configurations, against the gold evidence. Citation metrics are format compliance (at least one valid id, no invalid id, at least half the sentences cited), validity, and paper- and section-level precision against the gold chunks. No human scores are reported; a scoring sheet for the two authors is provided."));

// ---------------- VIII. Results -----------------
add(H1("Evaluation and Results"),
  H2("Retrieval"),
  table("Retrieval on the 35 answerable questions (chunk size 900; H = chunk Hit, S = section hit, P = paper recall)", ["Mode", "H@1", "H@3", "H@5", "H@10", "S@3", "P@5", "MRR"],
    ["dense", "bm25", "hybrid"].map(m => { const r = absRow(900, m); return [m === "hybrid" ? `hybrid (α=${rag.alpha})` : m, fmt(r["hit@1"],2), fmt(r["hit@3"],2), fmt(r["hit@5"],2), fmt(r["hit@10"],2), fmt(r["section_hit@3"],2), fmt(r["paper_recall@5"],2), fmt(r.mrr,2)]; }),
    [1250, 520, 520, 520, 566, 520, 520, 480]),
  figure(FIG("retrieval_ablation.png"), "Ablation over chunk size and retrieval mode (left) and Hit@k / paper recall@k versus k (right).", 330),
  P(NARR.retrieval),
  H2("Generation: Base LLM vs. Base RAG vs. LoRA RAG"),
  table("Benchmark results (43 questions; rates over the relevant category)", ["Metric", "C1 Base", "C2 RAG", "C3 LoRA+RAG"], NARR.benchRows(B), [2100, 900, 900, 996]),
  figure(FIG("benchmark_comparison.png"), "Benchmark metrics for the three configurations (n/a = not applicable without retrieval).", 330),
  P(NARR.generation),
  P(NARR.latency));

// ---------------- IX. Error analysis -----------------
add(H1("Error Analysis"), ...NARR.failures.map(f => P(f)));

// ---------------- X. Limitations, XI. Conclusion -----------------
add(H1("Limitations"), ...NARR.limitations.map(l => bullet(l)));
add(H1("Conclusion"), P(NARR.conclusion));

// ---------------- References -----------------
const refs = require("./references.js");
const refParas = [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 140, after: 60 }, keepNext: true, children: [run("REFERENCES", { size: 20 })] }),
  ...refs.map((r, i) => new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 30, line: 200 },
    indent: { left: 360, hanging: 360 }, children: [run(`[${i + 1}]\t`, { size: 16 }), ...L.rich(r, { size: 16 })] }))];

// ---------------- Title block (single column) -----------------
const title = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 }, children: [run("Silicon Research Copilot: An AI-Assisted Research Framework for RISC-V Verification, Machine Learning-Driven EDA, and Hardware Accelerator Design", { size: 44 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 }, children: [run("Rehmat Ali (Reg. No. 2023609) and Sajjad Akbar Khan (Reg. No. 2023634)", { size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 }, children: [run("Department of Computer Engineering", { size: 20, italics: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 }, children: [run("GIK Institute of Engineering Sciences and Technology, Topi, Pakistan", { size: 20, italics: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [run("DS462 Generative AI with Large Language Models — Semester Project Report", { size: 18 })] }),
];

const page = { size: { width: 12240, height: 15840 }, margin: { top: 1080, bottom: 1080, left: 1080, right: 1080 } };
const doc = new Document({
  creator: "Rehmat Ali; Sajjad Akbar Khan", title: "Silicon Research Copilot - IEEE project report",
  styles: { default: { document: { run: { font: "Times New Roman", size: 20 } } } },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 300, hanging: 200 } } } }] }] },
  sections: [
    { properties: { page }, children: title },
    { properties: { page, type: SectionType.CONTINUOUS, column: { count: 2, space: 360 } }, children: [abstract, indexTerms, ...body, ...refParas] },
  ],
});
const out = path.join(ROOT, "docs/report/Silicon_Research_Copilot_IEEE_Report.docx");
Packer.toBuffer(doc).then(b => { fs.writeFileSync(out, b); console.log("wrote", out); });
