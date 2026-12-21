# Screenshot and demo-evidence checklist

No terminal screenshots were fabricated. The images in `results/figures/` are charts drawn
by `python main.py figures` from the real result files. The screenshots below have to be
captured by the team on their own machine (VS Code terminal / browser) while running the
commands. Save them in `docs/screenshots/` with the suggested file name.

| # | What to capture | Command to run | Suggested file | Status |
|---|---|---|---|---|
| **Phase 1** |||||
| 1 | Encoder-only training log + final accuracy | `python main.py train-phase1 --variant encoder_only` | `p1_encoder_train.png` | to capture |
| 2 | Decoder-only training + generated text | `python main.py train-phase1 --variant decoder_only` then open `results/phase1/decoder_only/sanity_checks.json` | `p1_decoder.png` | to capture |
| 3 | Encoder-decoder training + generated headings | `python main.py train-phase1 --variant encoder_decoder` | `p1_encdec.png` | to capture |
| 4 | Attention mask demonstration | `results/figures/phase1_attention_masks.png` (generated) + `pytest phase1_transformers/tests -q -k mask` | `p1_masks_tests.png` | figure generated; test run to capture |
| 5 | Training loss plots | `results/figures/phase1_loss_curves.png` | (already an image) | generated |
| **Phase 2** |||||
| 6 | PDF ingestion log (pages, blocks, chunks per paper) | `python main.py ingest` | `p2_ingest.png` | to capture |
| 7 | Chunk example with metadata | `python -c "import json;print(json.loads(open('data/processed/chunks.jsonl').readline()))"` | `p2_chunk.png` | to capture |
| 8 | Embedding / FAISS index build | `python main.py build-index` | `p2_index.png` | to capture |
| 9 | Retrieval output with scores | `python main.py ask "What are the two main components of Timeloop?"` (evidence table) | `p2_retrieval.png` | to capture |
| 10 | Grounded answer with citations | same command, answer part | `p2_answer.png` | to capture |
| 11 | Insufficient-evidence fallback (threshold gate) | `python main.py ask "Which EDA company was founded first?"` (domain score 0.553, max cosine 0.592 < 0.60 in our check, so the gate fires before the LLM) | `p2_insufficient.png` | to capture |
| **Phase 3** |||||
| 12 | Dataset formatting (one training example) | `python -c "import json;print(json.dumps(json.loads(open('data/processed/sft_train.jsonl').readline()),indent=1))"` | `p3_dataset.png` | to capture |
| 13 | PEFT configuration / trainable parameters | `python main.py train-lora --smoke` (first log lines) | `p3_peft_config.png` | to capture |
| 14 | Training execution | `results/logs/lora_train.log` or a live run | `p3_training.png` | to capture |
| 15 | Adapter saved | `dir results\phase3\adapter` | `p3_adapter.png` | to capture |
| 16 | Before-and-after output | `python main.py ask "<q>"` vs `python main.py ask "<q>" --adapter results/phase3/adapter` | `p3_before_after.png` | to capture |
| **Integrated system** |||||
| 17 | Normal question (Streamlit) | `streamlit run app/streamlit_app.py` | `ui_normal.png` | to capture |
| 18 | Multi-paper comparison | ask Q33 or Q35 from the benchmark | `ui_compare.png` | to capture |
| 19 | Out-of-domain refusal | "Who won the 2018 FIFA World Cup?" | `ui_ood.png` | to capture |
| 20 | Failure case | e.g. C2 + "What is the retail price of the SiFive HiFive Unmatched RISC-V development board?" (invented price, case 1) or C3 + the RVVI question (wrong refusal, case 2) from `results/metrics/failure_cases.md` | `ui_failure.png` | to capture |
| 21 | Evaluation result table | `results/metrics/benchmark_scores.csv` + `results/figures/benchmark_comparison.png` | `eval_table.png` | to capture |
