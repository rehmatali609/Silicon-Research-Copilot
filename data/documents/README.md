# Research corpus

The PDFs are copyrighted by their publishers/authors and are **not redistributed** in
the ZIP. To reproduce the index, copy the 16 files into `data/documents/pdfs/` using the
file names listed under `filename:` in `corpus_manifest.yaml` (the manifest also gives
the original upload name and DOI/arXiv id of every paper, so each can be downloaded
from the publisher or arXiv).

| ID | Paper | Topic | Evidence |
|----|-------|-------|----------|
| P1 | Cui et al., RISC-V ISA Extensions: A Survey (IEEE Access 2023) | RISC-V ISA | full text |
| P2 | Tain et al., Survey of Verification of RISC-V Processors (JETTA 2025) | verification | full text |
| P3 | Huang et al., ML for EDA: A Survey (ACM TODAES 2021) | ML for EDA | full text |
| P4 | Qiu et al., Progress of Placement Optimization (Electronics 2023) | placement | full text |
| P5 | Mirhoseini et al., Chip Placement with Deep RL (arXiv 2020) | placement | full text |
| P6 | Lin et al., DREAMPlace (DAC 2019) | placement | full text |
| P7 | Ajayi et al., OpenROAD (GOMACTech 2019) | EDA flow | full text |
| P8 | Peccerillo et al., A survey on hardware accelerators (JSA 2022) | accelerators | full text |
| P9 | Hao et al., Intelligent and kernelized placement (Integration 2022) | placement | full text |
| P10 | Li et al., ML-based routing survey (Integration 2022) | EDA / routing | full text |
| P11 | Chen et al., Accelerator architectures for DNNs (Engineering 2020) | accelerators | full text |
| P12 | Yan et al., ML for placement and routing overview (arXiv 2022) | placement | full text |
| P13 | Inayat et al., Quickloop FPGA-assisted DSE (JSA 2024) | accelerators | full text |
| P14 | Vishwakarma et al., Computation- and complexity-aware DNN accelerators (IEEE Access 2026) | accelerators | full text |
| P15 | Chen, Emer, Sze, Eyeriss (ISCA 2016) | accelerators | full text |
| P16 | Parashar et al., Timeloop (ISPASS 2019) | accelerators | full text |

P15 and P16 were originally planned as abstract-only records; their full texts were
supplied, so they are ingested as full text. The pipeline still supports abstract-only
records (`evidence_type: abstract_only`, text in `abstracts/<ID>.txt`); their citations
are labelled "abstract" instead of a page number (tested in `phase2_rag/tests`).
De-duplication decisions for the other uploaded files are recorded at the top of
`corpus_manifest.yaml`.
