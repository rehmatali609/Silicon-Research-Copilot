# Test report

Run: 2026-12-15 20:26, command: `python -m pytest -q --junitxml=/home/user/Silicon_Research_Copilot/results/logs/pytest_junit.xml`  
Result: **37 passed, 0 failed, 0 skipped** (raw output: `results/logs/pytest_output.txt`, JUnit XML: `results/logs/pytest_junit.xml`).

| Module | Test | Expected outcome | Actual | Time (s) | Error details |
|---|---|---|---|---|---|
| test_phase1 | `test_sdpa_matches_manual_softmax` | Transformer internals behave as specified (shapes, masks, gradients, generation) | PASS | 0.01 |  |
| test_phase1 | `test_mha_shapes_and_head_split` | Transformer internals behave as specified (shapes, masks, gradients, generation) | PASS | 0.00 |  |
| test_phase1 | `test_causal_mask_is_lower_triangular` | Transformer internals behave as specified (shapes, masks, gradients, generation) | PASS | 0.00 |  |
| test_phase1 | `test_padding_mask_blocks_pad_keys` | Transformer internals behave as specified (shapes, masks, gradients, generation) | PASS | 0.00 |  |
| test_phase1 | `test_decoder_mask_combines_causal_and_padding` | Transformer internals behave as specified (shapes, masks, gradients, generation) | PASS | 0.00 |  |
| test_phase1 | `test_causal_attention_has_no_lookahead` | Transformer internals behave as specified (shapes, masks, gradients, generation) | PASS | 0.01 |  |
| test_phase1 | `test_padding_does_not_change_encoder_cls_output` | Transformer internals behave as specified (shapes, masks, gradients, generation) | PASS | 0.02 |  |
| test_phase1 | `test_positional_encoding_values` | Transformer internals behave as specified (shapes, masks, gradients, generation) | PASS | 0.00 |  |
| test_phase1 | `test_forward_shapes_all_variants` | Transformer internals behave as specified (shapes, masks, gradients, generation) | PASS | 0.01 |  |
| test_phase1 | `test_initial_loss_near_uniform` | Transformer internals behave as specified (shapes, masks, gradients, generation) | PASS | 0.01 |  |
| test_phase1 | `test_backprop_and_overfit_tiny_batch[enc]` | Transformer internals behave as specified (shapes, masks, gradients, generation) | PASS | 1.32 |  |
| test_phase1 | `test_backprop_and_overfit_tiny_batch[dec]` | Transformer internals behave as specified (shapes, masks, gradients, generation) | PASS | 0.23 |  |
| test_phase1 | `test_backprop_and_overfit_tiny_batch[s2s]` | Transformer internals behave as specified (shapes, masks, gradients, generation) | PASS | 0.51 |  |
| test_phase1 | `test_generation_and_greedy_decode` | Transformer internals behave as specified (shapes, masks, gradients, generation) | PASS | 0.02 |  |
| test_phase1 | `test_tokenizer_roundtrip_and_specials` | Transformer internals behave as specified (shapes, masks, gradients, generation) | PASS | 0.00 |  |
| test_phase2 | `test_clean_text_dehyphenates_and_fixes_ligatures` | Ingestion, chunking, metadata, retrieval, citation validation and fallback behave as specified | PASS | 0.00 |  |
| test_phase2 | `test_pdf_loading_pages_and_sections` | Ingestion, chunking, metadata, retrieval, citation validation and fallback behave as specified | PASS | 0.42 |  |
| test_phase2 | `test_chunking_respects_size_sections_and_metadata` | Ingestion, chunking, metadata, retrieval, citation validation and fallback behave as specified | PASS | 0.33 |  |
| test_phase2 | `test_abstract_only_record` | Ingestion, chunking, metadata, retrieval, citation validation and fallback behave as specified | PASS | 0.00 |  |
| test_phase2 | `test_noise_filter` | Ingestion, chunking, metadata, retrieval, citation validation and fallback behave as specified | PASS | 0.00 |  |
| test_phase2 | `test_citation_validation_removes_hallucinated_ids` | Ingestion, chunking, metadata, retrieval, citation validation and fallback behave as specified | PASS | 0.00 |  |
| test_phase2 | `test_citation_rendering_uses_stored_metadata_only` | Ingestion, chunking, metadata, retrieval, citation validation and fallback behave as specified | PASS | 0.00 |  |
| test_phase2 | `test_citation_extraction_variants` | Ingestion, chunking, metadata, retrieval, citation validation and fallback behave as specified | PASS | 0.00 |  |
| test_phase2 | `test_metrics` | Ingestion, chunking, metadata, retrieval, citation validation and fallback behave as specified | PASS | 0.00 |  |
| test_phase2 | `test_benchmark_size_and_gold_resolution` | Ingestion, chunking, metadata, retrieval, citation validation and fallback behave as specified | PASS | 0.06 |  |
| test_phase2 | `test_chunk_metadata_complete` | Ingestion, chunking, metadata, retrieval, citation validation and fallback behave as specified | PASS | 0.01 |  |
| test_phase2 | `test_retrieval_and_threshold_fallback` | Ingestion, chunking, metadata, retrieval, citation validation and fallback behave as specified | PASS | 2.85 |  |
| test_phase2 | `test_pipeline_guardrails_without_llm` | Ingestion, chunking, metadata, retrieval, citation validation and fallback behave as specified | PASS | 0.17 |  |
| test_phase3 | `test_dataset_size_and_format` | Dataset format/size, no leakage, prompt masking, LoRA config and adapter reload work | PASS | 0.01 |  |
| test_phase3 | `test_no_benchmark_leakage` | Dataset format/size, no leakage, prompt masking, LoRA config and adapter reload work | PASS | 0.08 |  |
| test_phase3 | `test_tokenization_masks_prompt_tokens` | Dataset format/size, no leakage, prompt masking, LoRA config and adapter reload work | PASS | 0.37 |  |
| test_phase3 | `test_lora_config_and_trainable_parameters` | Dataset format/size, no leakage, prompt masking, LoRA config and adapter reload work | PASS | 0.94 |  |
| test_phase3 | `test_adapter_reload_and_inference` | Dataset format/size, no leakage, prompt masking, LoRA config and adapter reload work | PASS | 1.08 |  |
| test_integration | `test_domain_question_is_answered_with_valid_citations` | End-to-end Copilot answers, refuses and logs correctly | PASS | 6.55 |  |
| test_integration | `test_out_of_domain_question_is_refused` | End-to-end Copilot answers, refuses and logs correctly | PASS | 0.04 |  |
| test_integration | `test_answer_record_is_loggable` | End-to-end Copilot answers, refuses and logs correctly | PASS | 4.51 |  |
| test_integration | `test_lora_adapter_integration` | End-to-end Copilot answers, refuses and logs correctly | PASS | 4.06 |  |
