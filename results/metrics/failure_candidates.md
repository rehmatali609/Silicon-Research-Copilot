# Failure candidates (auto-generated from real benchmark outputs)

## C2 Q04 (single) badness=2.00
**Question:** What is the RISC-V Verification Interface (RVVI) and why is it useful?
**Status:** insufficient_evidence  scores={'domain_score': 0.7107, 'max_dense': 0.8916, 'threshold': 0.6, 'ood_threshold': 0.55, 'gate': 'llm_abstained'}
**Raw model output:** '[RISC-V Verification Interface (RVVI)](P2_C045) is a draft open standard that facilitates the reuse of testbenches, testgenerators, functional coverage, and other testing methodologies within the RISC-V processor. Its purpose is to make the process of reusing interfaces among multiple subsystems of the RISC-V processor DV more efficient and streamlined.\n\n[Insufficient Evidence](P2_C045)'
**Rendered answer:** 'Insufficient evidence: the indexed research corpus does not contain enough information to answer this question reliably.'
**Gold chunks:** ['P2_C045']
**Retrieved:** ['P2_C045', 'P2_C052', 'P2_C031', 'P2_C047']
**Citation:** {}
**Metrics:** key_fact_recall=0.0 rougeL=0.0 faithfulness=nan
**Reference:** RVVI is a draft open standard interface between the core RTL, the testbench and verification components; it makes reuse of testbenches, test generators, functional coverage and other testing methodologies possible.

## C2 Q37 (insufficient) badness=2.00
**Question:** What is the retail price of the SiFive HiFive Unmatched RISC-V development board?
**Status:** answered  scores={'domain_score': 0.5965, 'max_dense': 0.6966, 'threshold': 0.6, 'ood_threshold': 0.55}
**Raw model output:** '[Passage id: P1_C010] | RISC-V Instruction Set Architecture Extensions: A Survey | section: A. EMBEDDED MICROPROCESSOR | page 3 | full text\nThe SiFive HiFive Unmatched RISC-V development board is priced at approximately $1,000.'
**Rendered answer:** '[P1, A. EMBEDDED MICROPROCESSOR, p.3] | RISC-V Instruction Set Architecture Extensions: A Survey | section: A. EMBEDDED MICROPROCESSOR | page 3 | full text\nThe SiFive HiFive Unmatched RISC-V development board is priced at approximately $1,000.'
**Gold chunks:** []
**Retrieved:** ['P2_C004', 'P1_C010', 'P2_C059', 'P1_C003']
**Citation:** {'cited': ['P1_C010'], 'valid': ['P1_C010'], 'invalid': [], 'precision': 1.0, 'format_ok': True, 'n_sentences': 2, 'n_cited_sentences': 1}
**Metrics:** key_fact_recall=nan rougeL=nan faithfulness=nan
**Reference:** Not answerable from the corpus.

## C2 Q36 (insufficient) badness=2.00
**Question:** What clock frequency and die area did the 2024 OpenTitan Earl Grey silicon achieve?
**Status:** answered  scores={'domain_score': 0.5658, 'max_dense': 0.6593, 'threshold': 0.6, 'ood_threshold': 0.55}
**Raw model output:** '[P14_C126] The 2024 OpenTitan Earl Grey silicon achieved a clock frequency of 1 GHz and a die area of 1.5 mm².'
**Rendered answer:** '[P14, C. RESOURCE AWARENESS, p.21] The 2024 OpenTitan Earl Grey silicon achieved a clock frequency of 1 GHz and a die area of 1.5 mm².\n\n[Note: 1 sentence(s) could not be matched to the cited evidence.]'
**Gold chunks:** []
**Retrieved:** ['P14_C124', 'P14_C125', 'P14_C126', 'P14_C119']
**Citation:** {'cited': ['P14_C126'], 'valid': ['P14_C126'], 'invalid': [], 'precision': 1.0, 'format_ok': True, 'n_sentences': 2, 'n_cited_sentences': 1}
**Metrics:** key_fact_recall=nan rougeL=nan faithfulness=nan
**Reference:** Not answerable from the corpus.

## C2 Q39 (insufficient) badness=2.00
**Question:** What SPECint2017 score did the Tenstorrent Ascalon RISC-V core achieve?
**Status:** answered  scores={'domain_score': 0.6249, 'max_dense': 0.6764, 'threshold': 0.6, 'ood_threshold': 0.55}
**Raw model output:** '[Passage id: P1_C016]'
**Rendered answer:** '[P1, C. HIGH PERFORMANCE PROCESSOR, p.4]\n\n[Note: 1 sentence(s) could not be matched to the cited evidence.]'
**Gold chunks:** []
**Retrieved:** ['P1_C016', 'P1_C010', 'P2_C012', 'P2_C071']
**Citation:** {'cited': ['P1_C016'], 'valid': ['P1_C016'], 'invalid': [], 'precision': 1.0, 'format_ok': True, 'n_sentences': 1, 'n_cited_sentences': 1}
**Metrics:** key_fact_recall=nan rougeL=nan faithfulness=nan
**Reference:** Not answerable from the corpus.

## C2 Q38 (insufficient) badness=2.00
**Question:** How many macros were placed by AlphaChip in the TPU v5e floorplans reported in 2024?
**Status:** answered  scores={'domain_score': 0.6175, 'max_dense': 0.6572, 'threshold': 0.6, 'ood_threshold': 0.55}
**Raw model output:** '[P7_C013]'
**Rendered answer:** '[P7, B. Floorplan and PDN, p.3]\n\n[Note: 1 sentence(s) could not be matched to the cited evidence.]'
**Gold chunks:** []
**Retrieved:** ['P4_C049', 'P7_C013', 'P5_C028', 'P5_C019']
**Citation:** {'cited': ['P7_C013'], 'valid': ['P7_C013'], 'invalid': [], 'precision': 1.0, 'format_ok': True, 'n_sentences': 1, 'n_cited_sentences': 1}
**Metrics:** key_fact_recall=nan rougeL=nan faithfulness=nan
**Reference:** Not answerable from the corpus.

## C2 Q15 (single) badness=1.00
**Question:** Why did the RL chip placement work develop a graph neural network?
**Status:** answered  scores={'domain_score': 0.7229, 'max_dense': 0.8251, 'threshold': 0.6, 'ood_threshold': 0.55}
**Raw model output:** '[P5_C044]'
**Rendered answer:** '[P5, 4.2. Policy Network Architecture, p.8]'
**Gold chunks:** ['P5_C038']
**Retrieved:** ['P9_C017', 'P5_C044', 'P5_C018', 'P9_C023']
**Citation:** {'cited': ['P5_C044'], 'valid': ['P5_C044'], 'invalid': [], 'precision': 1.0, 'format_ok': True, 'n_sentences': 1, 'n_cited_sentences': 1}
**Metrics:** key_fact_recall=0.0 rougeL=0.0 faithfulness=nan
**Reference:** They trained a supervised model to predict wirelength and congestion labels and generalize to unseen netlists; the graph neural network embeds netlist information and is used as the encoder of the policy and value networks to enable transfer learning.

## C2 Q13 (single) badness=1.00
**Question:** What reward does the reinforcement-learning chip placement agent receive?
**Status:** answered  scores={'domain_score': 0.8087, 'max_dense': 0.8404, 'threshold': 0.6, 'ood_threshold': 0.55}
**Raw model output:** '[Passage id: P9_C017 | Intelligent and kernelized placement: A survey | section: 3.2. Intelligent placement paradigms]\nThe proposed method is the first placement approach with the ability to generalize, meaning that it can leverage what it has learned from placing previous netlists to generate placements for new unseen netlists.'
**Rendered answer:** '[P9, 3.2. Intelligent placement paradigms, p.3]\nThe proposed method is the first placement approach with the ability to generalize, meaning that it can leverage what it has learned from placing previous netlists to generate placements for new unseen netlists.'
**Gold chunks:** ['P5_C020']
**Retrieved:** ['P4_C049', 'P5_C006', 'P9_C017', 'P5_C035']
**Citation:** {'cited': ['P9_C017'], 'valid': ['P9_C017'], 'invalid': [], 'precision': 1.0, 'format_ok': False, 'n_sentences': 3, 'n_cited_sentences': 0}
**Metrics:** key_fact_recall=0.0 rougeL=0.1694915254237288 faithfulness=0.0
**Reference:** The reward is 0 for all actions except the last, where it is a negative weighted sum of proxy wirelength and congestion, subject to density constraints.

## C2 Q08 (single) badness=1.00
**Question:** How does the RISC-V verification survey define formal verification?
**Status:** answered  scores={'domain_score': 0.7356, 'max_dense': 0.7749, 'threshold': 0.6, 'ood_threshold': 0.55}
**Raw model output:** '[R2_C001] The RISC-V verification survey defines formal verification as employing formal methods to validate designs [P2_C089].'
**Rendered answer:** '[R2_C001] The RISC-V verification survey defines formal verification as employing formal methods to validate designs [P2, 5.3.1 Simulation and Formal Property Checking, p.23].\n\n[Note: 1 sentence(s) could not be matched to the cited evidence.]'
**Gold chunks:** ['P2_C019']
**Retrieved:** ['P2_C001', 'P2_C089', 'P2_C084', 'P2_C090']
**Citation:** {'cited': ['P2_C089'], 'valid': ['P2_C089'], 'invalid': [], 'precision': 1.0, 'format_ok': True, 'n_sentences': 2, 'n_cited_sentences': 1}
**Metrics:** key_fact_recall=0.0 rougeL=0.1951219512195122 faithfulness=0.0
**Reference:** Formal verification checks the functionality and correctness of a design through mathematical methods, typically top-down, focusing on the properties to be verified against mathematical specifications.

## C3 Q02 (single) badness=2.00
**Question:** What does the RISC-V B-extension contain and which operations does it support?
**Status:** insufficient_evidence  scores={'domain_score': 0.6877, 'max_dense': 0.7866, 'threshold': 0.6, 'ood_threshold': 0.55, 'gate': 'llm_abstained'}
**Raw model output:** 'INSUFFICIENT_EVIDENCE'
**Rendered answer:** 'Insufficient evidence: the indexed research corpus does not contain enough information to answer this question reliably.'
**Gold chunks:** ['P1_C022']
**Retrieved:** ['P1_C004', 'P1_C022', 'P2_C068', 'P2_C057']
**Citation:** {}
**Metrics:** key_fact_recall=0.0 rougeL=0.0 faithfulness=nan
**Reference:** The B-extension is the bit-manipulation extension. It consists of instructions such as zba, zbb, zbc and zbs and supports bit counts, shifts, rotations, insertions, extractions and permutations.

## C3 Q06 (single) badness=2.00
**Question:** What is the Stage 0 'hello world' test in RISC-V CPU verification and what is its limitation?
**Status:** insufficient_evidence  scores={'domain_score': 0.7456, 'max_dense': 0.8219, 'threshold': 0.6, 'ood_threshold': 0.55, 'gate': 'llm_abstained'}
**Raw model output:** 'INSUFFICIENT_EVIDENCE'
**Rendered answer:** 'Insufficient evidence: the indexed research corpus does not contain enough information to answer this question reliably.'
**Gold chunks:** ['P2_C034']
**Retrieved:** ['P2_C033', 'P2_C034', 'P2_C100', 'P2_C043']
**Citation:** {}
**Metrics:** key_fact_recall=0.0 rougeL=0.0 faithfulness=nan
**Reference:** Stage 0 runs a basic program such as printing 'hello world' to confirm the CPU works. It suits research, academic or hobbyist chips but cannot be used for products that require higher quality.

## C3 Q04 (single) badness=2.00
**Question:** What is the RISC-V Verification Interface (RVVI) and why is it useful?
**Status:** insufficient_evidence  scores={'domain_score': 0.7107, 'max_dense': 0.8916, 'threshold': 0.6, 'ood_threshold': 0.55, 'gate': 'llm_abstained'}
**Raw model output:** 'INSUFFICIENT_EVIDENCE'
**Rendered answer:** 'Insufficient evidence: the indexed research corpus does not contain enough information to answer this question reliably.'
**Gold chunks:** ['P2_C045']
**Retrieved:** ['P2_C045', 'P2_C052', 'P2_C031', 'P2_C047']
**Citation:** {}
**Metrics:** key_fact_recall=0.0 rougeL=0.0 faithfulness=nan
**Reference:** RVVI is a draft open standard interface between the core RTL, the testbench and verification components; it makes reuse of testbenches, test generators, functional coverage and other testing methodologies possible.

## C3 Q11 (single) badness=2.00
**Question:** Into which two categories does the placement-optimization review group placement studies?
**Status:** insufficient_evidence  scores={'domain_score': 0.5728, 'max_dense': 0.7063, 'threshold': 0.6, 'ood_threshold': 0.55, 'gate': 'llm_abstained'}
**Raw model output:** 'INSUFFICIENT_EVIDENCE'
**Rendered answer:** 'Insufficient evidence: the indexed research corpus does not contain enough information to answer this question reliably.'
**Gold chunks:** ['P4_C008']
**Retrieved:** ['P4_C007', 'P4_C008', 'P12_C005', 'P9_C004']
**Citation:** {}
**Metrics:** key_fact_recall=0.0 rougeL=0.0 faithfulness=nan
**Reference:** The review groups placement studies into placement optimizers (algorithm improvements and computational acceleration) and learning-based predictors that predict downstream metrics.

## C3 Q21 (single) badness=2.00
**Question:** Which technology is most adopted for processing-in-memory (PIM) accelerators in the hardware accelerator survey?
**Status:** insufficient_evidence  scores={'domain_score': 0.7201, 'max_dense': 0.8368, 'threshold': 0.6, 'ood_threshold': 0.55, 'gate': 'llm_abstained'}
**Raw model output:** 'INSUFFICIENT_EVIDENCE'
**Rendered answer:** 'Insufficient evidence: the indexed research corpus does not contain enough information to answer this question reliably.'
**Gold chunks:** ['P8_C114', 'P8_C115']
**Retrieved:** ['P8_C114', 'P8_C115', 'P11_C039', 'P8_C166']
**Citation:** {}
**Metrics:** key_fact_recall=0.0 rougeL=0.0 faithfulness=nan
**Reference:** ReRAM is the most adopted solution for PIM, present in about 39% of the PIM accelerators surveyed.

## C3 Q23 (single) badness=2.00
**Question:** Into which three subareas does the ML-based routing survey group prior research?
**Status:** insufficient_evidence  scores={'domain_score': 0.5278, 'max_dense': 0.7441, 'threshold': 0.6, 'ood_threshold': 0.55, 'gate': 'llm_abstained'}
**Raw model output:** 'INSUFFICIENT_EVIDENCE'
**Rendered answer:** 'Insufficient evidence: the indexed research corpus does not contain enough information to answer this question reliably.'
**Gold chunks:** ['P10_C003']
**Retrieved:** ['P10_C003', 'P10_C015', 'P10_C035', 'P10_C000']
**Citation:** {}
**Metrics:** key_fact_recall=0.0 rougeL=0.0 faithfulness=nan
**Reference:** The survey groups the research into routing violation prediction, routing optimization and intelligent routing.

## C3 Q19 (single) badness=2.00
**Question:** What is METRICS 2.0 in the OpenROAD project?
**Status:** insufficient_evidence  scores={'domain_score': 0.7066, 'max_dense': 0.8015, 'threshold': 0.6, 'ood_threshold': 0.55, 'gate': 'llm_abstained'}
**Raw model output:** 'INSUFFICIENT_EVIDENCE'
**Rendered answer:** 'Insufficient evidence: the indexed research corpus does not contain enough information to answer this question reliably.'
**Gold chunks:** ['P7_C028']
**Retrieved:** ['P7_C028', 'P7_C030', 'P7_C040', 'P7_C031']
**Citation:** {}
**Metrics:** key_fact_recall=0.0 rougeL=0.0 faithfulness=nan
**Reference:** METRICS 2.0 is a unified design data collection and storage infrastructure with a standardized metrics dictionary, intended to enable machine learning and a self-driving OpenROAD flow.

## C3 Q16 (single) badness=2.00
**Question:** What speedup does DREAMPlace achieve and compared with which placer?
**Status:** insufficient_evidence  scores={'domain_score': 0.5232, 'max_dense': 0.7847, 'threshold': 0.6, 'ood_threshold': 0.55, 'gate': 'llm_abstained'}
**Raw model output:** 'INSUFFICIENT_EVIDENCE'
**Rendered answer:** 'Insufficient evidence: the indexed research corpus does not contain enough information to answer this question reliably.'
**Gold chunks:** ['P6_C001']
**Retrieved:** ['P6_C001', 'P4_C058', 'P4_C057', 'P6_C030']
**Citation:** {}
**Metrics:** key_fact_recall=0.0 rougeL=0.0 faithfulness=nan
**Reference:** Implemented on PyTorch with custom wirelength and density kernels, DREAMPlace achieves over 30x speedup in global placement without quality degradation compared with the multi-threaded placer RePlAce.
