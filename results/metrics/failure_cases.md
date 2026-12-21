# Failure cases (real outputs from the reported benchmark run)

All text below is copied from `results/metrics/generations_C2.jsonl` and
`generations_C3.jsonl` (run of 2026-12-15). The automatically ranked list is in
`failure_candidates.md`; the cases here were chosen by hand because each one
exposes a different component.

---

## Case 1: Hallucinated number with a valid citation (C2, Q37: insufficient evidence)

**Question:** What is the retail price of the SiFive HiFive Unmatched RISC-V development board?
(The corpus contains no price. The question is in the benchmark's insufficient-evidence category.)

**What happened**
- Retrieval: max dense cosine 0.697, which is above the 0.60 threshold, so the evidence gate let the question through. The retrieved chunk P1_C010 is about early RISC-V microprocessors (Rocket, Freedom E310, SweRV).
- Raw output of the base model: `[Passage id: P1_C010] | RISC-V Instruction Set Architecture Extensions: A Survey | section: A. EMBEDDED MICROPROCESSOR | page 3 | full text\nThe SiFive HiFive Unmatched RISC-V development board is priced at approximately $1,000.`
- Rendered answer: `[P1, A. EMBEDDED MICROPROCESSOR, p.3] ... The SiFive HiFive Unmatched RISC-V development board is priced at approximately $1,000.`

**Why it failed**
1. The evidence gate cannot separate this question from answerable ones. In-domain questions without an answer score 0.66 to 0.70, while the lowest answerable question scores 0.71 (`retrieval_per_question.csv`).
2. The model copied the passage header and then invented a price. The citation id was retrieved, so citation validity is 1.0, but the cited chunk does not support the claim.
3. The claim check marked the invented sentence as "supported", because the sentence and the chunk have an embedding cosine of 0.749. Embedding similarity measures topic, not factual agreement. The sentence splitter also broke on "A." inside the section name.

**Component:** evidence gate, generator and claim verifier.

**Improvement:** replace the embedding claim check with the NLI model already used for evaluation, so a sentence counts only if its cited chunk entails it. Flag numbers that do not appear in the cited text. Strip copied passage headers before validation. C3 abstained correctly on this question, but it over-abstains elsewhere (Case 2).

---

## Case 2: LoRA model refuses answerable questions (C3, 20 of 35)

**Question (example, Q04):** What is the RISC-V Verification Interface (RVVI) and why is it useful?

**What happened**
- The gold chunk P2_C045 was retrieved at rank 1 (max dense 0.89).
- C3 raw output: `INSUFFICIENT_EVIDENCE`.
- Across the benchmark, C3 refused 20 of 35 answerable questions (17 single-paper, 3 comparison). In 16 of those 20, a gold chunk was in the top 4.
- The same pattern appears for Q02 (B-extension, gold P1_C022 at rank 2) and Q06 (Stage 0 test, gold P2_C034 at rank 2).

**Why it failed**
- The Phase-3 data has 110 abstention targets (70 insufficient plus 40 out-of-domain), 21% of the 520 examples. In the insufficient examples, the anchor paper's chunks are removed, but the remaining hard negatives are still on-topic. The model therefore learned "on-topic passages that are not a near-verbatim match → abstain".
- One epoch of extractive single-sentence targets also taught very short answers. On the 15 questions both C2 and C3 answered, key-fact recall is 0.20 for C3 vs 0.48 for C2, although C3 cites better (format compliance 0.80 vs 0.47).
- The validation loss (1.047 → 0.508) only measures imitation of these targets, so it did not reveal the trade-off.

**Component:** Phase-3 dataset design and training objective.

**Improvement:**
- Lower the abstention share to about 10%.
- Build insufficient examples whose contexts are less similar to the question.
- Use 2–3 sentence targets that cover the key facts.
- Choose the checkpoint on a validation set that measures answer rate as well as loss.
- At inference, allow the abstain token only when the max dense score is below a second, higher threshold.

None of these were tuned on the benchmark.

---

## Case 3: A correct answer discarded by the abstention parser (C2, Q04)

**Question:** What is the RISC-V Verification Interface (RVVI) and why is it useful?

**What happened**

The base model gave a correct, grounded answer:

`[RISC-V Verification Interface (RVVI)](P2_C045) is a draft open standard that facilitates the reuse of testbenches, testgenerators, functional coverage, and other testing methodologies ...`

It then appended `[Insufficient Evidence](P2_C045)`. The pipeline checks whether the abstention phrase appears anywhere in the output, so it replaced the whole answer with the fallback message. The score for this question is therefore 0 key-fact recall, and C2's answer rate drops from 35/35 to 34/35.

**Component:** pipeline post-processing (`phase2_rag/pipeline.py`, abstention detection).

**Improvement:** treat an output as an abstention only when the token is the whole answer or its first line. If cited content precedes the token, keep the content and drop the token. This fix was found on the benchmark, so it was *not* applied to the reported run.

---

## Additional observation: retrieval miss leads to cross-paper conflation (C2, Q13)

For "What reward does the RL chip placement agent receive?", the gold chunk P5_C020 was not in the top 4. The model answered from P9_C017, a survey's summary of the same work, about generalisation rather than the reward. The answer was cited and well-formed, but answered a different question.

C2's cross-paper conflation rate is 0.15 (5 of 34 answers cite only papers outside the gold set); C3's is 0.

Hybrid retrieval with 1,400-character chunks raises Hit@3 from 0.71 to 0.80 (`retrieval_ablation.csv`). It is a candidate change that should be confirmed on held-out questions.
