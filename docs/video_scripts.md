# Video scripts (word for word)

**Speakers:** Sajjad Akbar Khan (**SAJJAD**) and Rehmat Ali (**REHMAT**).

**Length.** The handout asks for 7–10 minutes per video and says no video may exceed 12 minutes. Each script below runs about 9 minutes at a relaxed pace of roughly 130 words per minute.

**Who presents what.** This split matches the code walkthrough plan:

| Presenter | Video 1 | Video 2 |
|---|---|---|
| Rehmat | Phase 1, LoRA (C3) demo, limitations | Phase 1 code and Phase 3 code |
| Sajjad | Introduction, RAG demo, evaluation | Phase 2 code, integration and evaluation code |

The handout requires each of you to explain code you actually wrote. If your real split was different, swap the names on those blocks. The handoff lines are written so they still work after a swap.

**How to read the script**
- Lines in *[brackets]* are stage directions. Do not read them aloud.
- Every number in the script comes from our run of 15 December 2026, from `results/metrics/`.
- Decoding is greedy, so the live answers should match the run. If an answer on screen differs, say "the wording here differs slightly from our benchmark run" and continue. Do not read out a number that is not on screen or in the files.

**Before recording**

1. Activate the venv.
2. Set the model cache and offline mode, so nothing downloads during the recording:
   ```powershell
   $env:HF_HUB_OFFLINE="1"
   ```
3. Start the app with `streamlit run app/streamlit_app.py`.
4. Ask one warm-up question so the model is already loaded.
5. Open these files in tabs: `results/figures/architecture.png`, `phase1_loss_curves.png`, `retrieval_ablation.png`, `benchmark_comparison.png`, `phase3_lora_loss.png`, and `results/metrics/failure_cases.md`.
6. Close every other program. The model runs on the CPU, and other programs make it very slow.

---

## VIDEO 1: System demo and evaluation (about 9 minutes)

### 0:00–0:45 · Introduction · SAJJAD
*[Camera on both of you, or a title slide with the project title, both names and registration numbers.]*

**SAJJAD:** Assalam-o-Alaikum. I am Sajjad Akbar Khan, registration number 2023634.

**REHMAT:** And I am Rehmat Ali, registration number 2023609.

**SAJJAD:** This is our DS462 project, the Silicon Research Copilot. Engineers who work on RISC-V processors, chip design tools and hardware accelerators read a lot of research papers. A normal chatbot can answer their questions, but it cannot tell you which paper, which section or which page the answer came from, and sometimes it simply makes things up. Our Copilot answers only from sixteen research papers that we indexed, and every answer carries a citation to the paper, the section and the page. One thing we want to say clearly at the start: the Copilot summarises literature. It does not run any verification, placement or chip design tool. Rehmat will now show how the system is built.

### 0:45–1:45 · Architecture · REHMAT
*[Show `architecture.png`. Point at each box as you mention it.]*

**REHMAT:** Thank you, Sajjad. The project has three phases.
- In Phase 1 we wrote three Transformer models from scratch in PyTorch, to understand attention and masking from the inside.
- Phase 2 is the retrieval-augmented generation pipeline you see here. The blue boxes run once, offline. We read the sixteen PDFs, split them into 1,389 chunks that never cross a section boundary, and store each chunk with its paper ID, section and page. We embed the chunks with the bge-small model and put them in a FAISS index, next to a BM25 keyword index.
- The red boxes run for every question. First an out-of-domain gate checks whether the question is about our field at all. Then hybrid retrieval picks the top four chunks. If even the best match is weak, the system says "insufficient evidence" and does not call the language model. Otherwise, the Qwen 2.5 half-billion-parameter model writes an answer using only those passages, and a citation validator checks every citation.
- Phase 3, the orange box, adds a small LoRA adapter that we fine-tuned to make the model follow this citation format.

Sajjad will now show it working.

### 1:45–3:45 · Live demo: grounded answers · SAJJAD
*[Streamlit app, sidebar on "Base LLM + RAG (C2)", top-k 4.]*

**SAJJAD:** This is our Streamlit app. In the sidebar I am using configuration C2: the base model with retrieval. I will ask: *"What are the two main components of Timeloop?"*

*[Type it and press Enter. Wait for the answer, about 8–10 seconds.]*

**SAJJAD:** The answer says Timeloop has a model, which gives performance, area and energy projections, and a mapper, which searches the mapspace. Look at the citation: P16, section IV, "Timeloop Overview", page 3. That page number does not come from the language model. The model writes only a short passage ID, and our code looks up the section and page in the stored metadata, so the page cannot be invented.

*[Scroll down to "Retrieved evidence" and open the first expander.]*

**SAJJAD:** Here are the four passages the answer was built from, each with its similarity score, so a reader can check the claim directly. Above them is the claim-verification table. It compares every sentence of the answer with the passage it cites.

Now a harder, cross-paper question: *"Compare the dataflow of Eyeriss with the dataflow of the TPU systolic array."*

*[Type it, wait, then point at the answer.]*

**SAJJAD:** It retrieves from the Eyeriss paper, P15, and cites the dataflow implementation section on page 7. But notice what is missing: it only describes Eyeriss and does not really compare the two. A half-billion-parameter model struggles to combine two sources, and we see the same weakness in the benchmark. Rehmat will show what happens when the question cannot or should not be answered.

### 3:45–4:45 · Live demo: refusals · REHMAT
**REHMAT:** A good assistant must know when to say "I don't know." First, an out-of-domain question: *"Who won the 2018 FIFA World Cup?"*

*[Type it. The red status "out_of_domain" appears immediately.]*

**REHMAT:** It is refused instantly, because the domain score is far below our threshold of 0.55. The language model is never called, so the latency is almost zero.

Second, a question that sounds like our field but is not covered by our papers: *"Which EDA company was founded first?"*

*[Type it. The orange status "insufficient_evidence" appears.]*

**REHMAT:** Here the gate scores at the bottom show the best match has a cosine similarity of 0.59, below our evidence threshold of 0.60. So the system answers "insufficient evidence" instead of guessing. I will be honest: this threshold does not catch everything. In the evaluation, Sajjad will show questions that slipped through.

### 4:45–5:45 · Live demo: LoRA model (C3) · REHMAT
*[Switch the sidebar to "LoRA LLM + RAG (C3)". Loading takes a few seconds.]*

**REHMAT:** Now I switch to C3: the same retrieval, but with our LoRA adapter on top of the model. I ask: *"What is the RISC-V V-extension and how does it differ from conventional fixed-length SIMD instructions such as Intel AVX?"*

*[Wait for the answer.]*

**REHMAT:** The answer is one clean sentence with a citation at the end: P1, Non-privileged ISA extensions, page 5. This is exactly the format we trained for. Now a second question: *"What is the RISC-V Verification Interface (RVVI) and why is it useful?"*

*[Wait. It shows "insufficient evidence".]*

**REHMAT:** It refuses, and this refusal is wrong. Open the evidence and you can see that the correct passage was retrieved at rank one. This is the most important finding of Phase 3: our fine-tuned model became too cautious. Sajjad will show how often this happened.

### 5:45–7:45 · Evaluation results · SAJJAD
*[Show `benchmark_comparison.png`, then `benchmark_scores.csv` or Table IV of the report.]*

**SAJJAD:** We wrote a benchmark of 43 questions:
- 31 about a single paper, covering all sixteen papers;
- 4 comparison questions;
- 4 in-domain questions whose answer is not in our papers;
- 4 completely off-topic questions.

For each answerable question we stored the exact evidence sentence, so we know the correct chunk. We compared three configurations: C1 is the base model without retrieval, C2 adds retrieval, and C3 adds retrieval and the LoRA adapter.

The clearest result is retrieval. Without it, C1 answers every question fluently, but it gets only 15 percent of the key facts. With retrieval, C2 gets 45 percent: three times more. C2 also refused all four off-topic questions, while C1 refused none.

C3 is a trade-off. Its citations are cleaner: format compliance rose from 0.50 to 0.80. It never cited a wrong paper, and it correctly abstained on three of the four unanswerable questions, where C2 abstained on none. But it refused 20 of the 35 answerable questions, so its key-fact recall fell to 8 percent. Our conclusion is that C2 is the best configuration we have, and that is why it is the default in the app. The LoRA adapter improved citation behaviour but not overall answer quality.

*[Show `retrieval_ablation.png`.]*

**SAJJAD:** For retrieval alone: with our 900-character chunks, the correct chunk is in the top three for 71 percent of questions and in the top five for 83 percent. The correct paper is in the top five 99 percent of the time. The keyword method BM25 beats pure embedding search on these technical questions, and our hybrid of both is best. Bigger 1,400-character chunks scored higher still, but we did not switch, because that would mean tuning on our test set. On latency: C2 takes about 8 seconds per question on four CPU cores, almost all of it spent generating text.

### 7:45–8:35 · Failure cases · SAJJAD, then REHMAT
*[Show `failure_cases.md`.]*

**SAJJAD:** Our first failure. We asked for the retail price of the SiFive HiFive Unmatched board, which is not in any of our papers. The similarity was just above the threshold, so the model answered "approximately 1,000 dollars" and cited a real passage about RISC-V processors. The citation was valid, but the claim was invented, and our embedding-based claim checker accepted it, because similarity measures the topic, not the truth. The fix is to check each sentence with the NLI model we already use in evaluation.

**REHMAT:** The second failure is the over-cautious LoRA model you saw in the demo. About a fifth of our training examples taught the model to say "insufficient evidence" even though their passages were on-topic. So it learned to refuse whenever no passage matched almost word for word. The fix is fewer, clearer refusal examples and longer target answers.

**SAJJAD:** And a third: in C2, the base model once wrote a correct RVVI answer but then added the words "insufficient evidence" at the end, and our parser threw the whole answer away. We found this bug on the benchmark, so we reported the run unchanged.

### 8:35–9:00 · Limitations and close · REHMAT
**REHMAT:** To summarise our limitations:
- We had no GPU, so we trained LoRA on a CPU for one epoch, and our GPU QLoRA notebook was not run.
- The half-billion-parameter model is a weak reader.
- Our scores are automatic, and our human scoring sheet is still to be completed.

Even so, retrieval with metadata-based citations made a small model three times more accurate and fully traceable. Thank you.

**SAJJAD:** Thank you.

---

## VIDEO 2: Technical code walkthrough (about 9 minutes)

*[VS Code with the project open. Increase the font size so the code is readable in the recording.]*

### 0:00–0:30 · Opening · SAJJAD, then REHMAT
**SAJJAD:** In this video we walk through the code. The repository has one folder per phase, `phase1_transformers`, `phase2_rag` and `phase3_peft`, plus shared settings in `configs` and the entry point `main.py`. I wrote Phase 2, the integration and the evaluation.

**REHMAT:** And I wrote Phase 1 and Phase 3, so I will start with the Transformers.

### 0:30–2:00 · Attention · REHMAT
*[Open `phase1_transformers/models/attention.py`, function `scaled_dot_product_attention`, line 24.]*

**REHMAT:** We did not use PyTorch's built-in Transformer. This function is the heart of every model:
1. It multiplies the queries by the transposed keys and divides by the square root of d_k, the size of each head. Without that division, the scores grow with the dimension and the softmax becomes too peaky.
2. Where the mask is False, we fill the score with minus infinity, so after the softmax that position gets exactly zero weight.
3. If a whole row is masked, softmax would return "not a number", so we replace those values with zero.
4. Finally, the weights multiply the values.

*[Scroll to `MultiHeadAttention._split`, line 54.]*

**REHMAT:** In multi-head attention, `_split` reshapes the tensor from batch, time, d_model to batch, heads, time, d_k. With d_model 128 and 4 heads, each head works in 32 dimensions in parallel. Afterwards we concatenate the heads back and apply the output projection.

### 2:00–3:00 · Masks and blocks · REHMAT
*[Open `models/masks.py`.]*

**REHMAT:** There are two masks. The padding mask has shape B by 1 by 1 by T, so it broadcasts over every head and every query, and hides padding keys. The causal mask is a lower-triangular T by T matrix: position i may only look at positions up to i. The decoder's self-attention uses both together.

*[Open `models/layers.py`, `EncoderBlock` line 30 and `DecoderBlock` line 44.]*

**REHMAT:** Each block uses pre-layer-norm: we normalise, apply attention, and add the residual; then normalise, apply the GELU feed-forward network, and add the residual again. In the encoder-decoder model, the decoder block has an extra cross-attention, where the queries come from the decoder and the keys and values come from the encoder's output.

*[Open `phase1_transformers/tests/test_phase1.py`, search "lookahead".]*

**REHMAT:** This test proves the causal mask works: we change a future token, and the earlier outputs of the decoder stay exactly the same. All fifteen Phase 1 tests pass.

### 3:00–3:30 · Phase 1 training and results · REHMAT
*[Show `phase1_loss_curves.png`.]*

**REHMAT:** We trained three tasks on the corpus text:
- The encoder classifies a paragraph into one of five topics. It reached 91 percent validation accuracy, against a 53 percent majority baseline.
- The decoder is a language model with perplexity 150, compared with about 5,500 for random guessing.
- The encoder-decoder generates a section heading, but it only gets 11 percent exactly right.

One bug we found and fixed: with the default embedding initialisation, our first decoder loss was about 118. Initialising weights with a small standard deviation of 0.02, as GPT-2 does, fixed it. Sajjad will now take us from these small models to the real pipeline.

### 3:30–4:30 · Ingestion and chunking · SAJJAD
*[Open `phase2_rag/ingestion/pdf_loader.py`, function `_is_heading`.]*

**SAJJAD:** Thank you, Rehmat. Phase 2 starts with reading the PDFs using PyMuPDF. The hardest part was finding section headings, because every publisher formats them differently. This function uses the font: a short line that is bold or larger than the body text, and looks like "IV. Results" or "3.2 Placement", is treated as a heading. We fixed it paper by paper, for IEEE Roman numerals, lettered subsections and ACM numbered lines. We also remove repeated headers and footers, join hyphenated words and drop the bibliography: 1,589 reference blocks in total.

*[Open `phase2_rag/chunking/chunker.py`.]*

**SAJJAD:** The chunker packs whole sentences up to 900 characters, with 150 characters of overlap. A chunk never crosses a section boundary, so every chunk has exactly one section and a page range. That metadata is what makes our citations trustworthy.

### 4:30–5:30 · Retrieval and guardrails · SAJJAD
*[Open `phase2_rag/retrieval/retriever.py`, method `retrieve`, line 63.]*

**SAJJAD:** Retrieval computes two scores for every chunk: dense cosine similarity from the embeddings, and BM25 keyword scores. Because the two are on different scales, we min-max normalise both and combine them as alpha times dense plus one minus alpha times BM25. Alpha is 0.3. We chose it on a separate development set of 200 generated questions, never on the benchmark. A separate `sufficient` flag uses the raw dense cosine, because the fused score is only relative within one query.

*[Open `phase2_rag/pipeline.py`, method `ask`, line 65.]*

**SAJJAD:** The `ask` method applies the guardrails in a fixed order: first the out-of-domain gate, which compares the question with ten short descriptions of our field; then the evidence threshold; and only then the language model. If the model itself answers with our abstain token, we return the fallback message. This is the line with the bug from our failure case 3: we check whether the token appears anywhere in the answer, not only whether it is the whole answer.

### 5:30–6:30 · Prompt and citation validation · SAJJAD
*[Open `phase2_rag/generation/prompts.py`.]*

**SAJJAD:** The prompt lists each passage with a short ID like P6_C031, tells the model to use only these passages, to end every sentence with an ID, and otherwise to output INSUFFICIENT_EVIDENCE. Short IDs are easy for a small model to copy.

*[Open `phase2_rag/citation_validation/validator.py`: `validate` line 53, `render` line 69, `verify_claims` line 88.]*

**SAJJAD:** The validator works in three steps:
1. `validate` extracts every ID, including malformed ones, and deletes any ID that was not actually retrieved for this question. That is why citation validity was 1.0 in both C2 and C3.
2. `render` replaces each valid ID with the paper, section and page from the metadata.
3. `verify_claims` checks each sentence against its cited chunk using embedding similarity. As you saw in Video 1, this last step is our weakest component. Rehmat will now explain how we fine-tuned the model.

### 6:30–7:45 · Phase 3 dataset · REHMAT
*[Open `phase3_peft/dataset/build_dataset.py`, function `main` line 86, then `answer_for` and `negatives`.]*

**REHMAT:** Thank you. Fine-tuning needs examples of the behaviour we want, so we built 520. There are four kinds:
- 330 answerable;
- 80 that need two passages;
- 70 where the evidence is missing;
- 40 off-topic.

For each example, the base model writes a question about one sentence of a chunk. The target answer is that sentence copied word for word, followed by the chunk ID. Because the answer is copied, no invented fact can enter the training data. The context is the correct chunk mixed with similar but wrong chunks from our real retriever. For the missing-evidence kind, we remove every chunk from the correct paper, and the target is the abstain token.

We also prevent leakage: the 95 benchmark chunks and their neighbours are banned, and any question too similar to a benchmark question is discarded. Looking back, the missing-evidence examples are the cause of our over-refusal, because their remaining passages were still on-topic.

### 7:45–8:40 · LoRA training · REHMAT
*[Open `configs/peft.yaml`, then `phase3_peft/training/train_lora.py`, functions `tokenize_example` line 31 and `load_model` line 44. Then show `phase3_lora_loss.png`.]*

**REHMAT:** LoRA freezes the original weight matrix W and learns a low-rank update: W plus alpha over r times B times A. B starts at zero, so training begins exactly at the base model. We used rank 16 and alpha 32 on the query, key, value and output projections. That is 2.16 million trainable parameters out of 496 million: 0.44 percent.

In `tokenize_example`, the prompt tokens get the label minus 100, so the loss is computed only on the answer the model should write. `load_model` also has a QLoRA mode with 4-bit quantisation for a Colab GPU, but we had no GPU, so we ran full-precision LoRA on the CPU: 57 steps in 73 minutes. Validation loss dropped from 1.05 to 0.51. As the benchmark showed, though, lower loss did not mean better answers.

### 8:40–9:00 · Evaluation code and close · SAJJAD
*[Open `phase2_rag/evaluation/run_benchmark.py`.]*

**SAJJAD:** Finally, `run_benchmark` generates answers for C1, C2 and C3 with the same questions and settings, caches them, and scores key-fact recall, ROUGE-L, NLI faithfulness and citation precision. Every number in our report is read from these result files. All 37 of our tests pass. Thank you for watching.

**REHMAT:** Thank you.

---

## Quick checklist for the recording

- [ ] Both of you speak in both videos, and each explains your own code.
- [ ] Each video is between 7 and 10 minutes. Check before uploading.
- [ ] The demo questions are typed exactly as written above.
- [ ] Read the numbers from the screen or from this script, never from memory.
- [ ] Do not show API keys, `.env` files or personal folders in VS Code or the terminal.
