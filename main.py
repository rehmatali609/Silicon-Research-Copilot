"""Silicon Research Copilot - single entry point.

    python main.py ingest            # PDFs -> section/page-aware chunks
    python main.py build-index       # embeddings + FAISS index
    python main.py train-phase1      # train the 3 from-scratch Transformers  (--smoke for a quick check)
    python main.py build-sft         # build the LoRA instruction dataset
    python main.py train-lora        # LoRA fine-tuning                         (--smoke for a quick check)
    python main.py ask "question"    # ask the Copilot (--no-rag, --adapter PATH, --top-k K, --json)
    python main.py chat              # interactive loop
    python main.py eval-retrieval    # Recall@k / MRR + ablation (--ablation)
    python main.py benchmark         # C1/C2/C3 benchmark (--configs C2 C3, --score-only)
    python main.py figures           # regenerate all charts from result files
"""
from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _run_module(mod: str, extra: list[str]) -> None:
    import runpy

    sys.argv = [mod] + extra
    runpy.run_module(mod, run_name="__main__")


def _print_answer(a, as_json: bool) -> None:
    if as_json:
        print(json.dumps(a.to_dict(), indent=2, ensure_ascii=False))
        return
    print(f"\n[{a.status}]  {a.answer}\n")
    if a.evidence:
        print("Evidence retrieved:")
        for e in a.evidence:
            print(f"  {e['chunk_id']:<9} {e['paper_id']:<4} p.{e['page_start']:<3} {e['section'][:45]:<45} "
                  f"dense={e['dense_score']:.3f} ({e['evidence_type']})")
    if a.citation:
        print(f"Citation check: valid={a.citation['valid']} invalid={a.citation['invalid']} format_ok={a.citation['format_ok']}")
    if a.claims:
        print("Claim verification:")
        for c in a.claims:
            print(f"  {'OK ' if c['supported'] else '?? '} sim={c['best_similarity']:.2f} {c['sentence'][:90]}")
    print(f"Scores: {a.scores}  latency: {a.latency.get('total_s', 0):.1f}s")
    print("Note: this assistant summarises literature; it does not run verification, placement or EDA tools.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Silicon Research Copilot")
    ap.add_argument("command", choices=["ingest", "build-index", "train-phase1", "build-sft", "train-lora", "ask",
                                        "chat", "eval-retrieval", "benchmark", "figures"])
    ap.add_argument("question", nargs="?")
    ap.add_argument("--no-rag", action="store_true")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--json", action="store_true")
    a, extra = ap.parse_known_args()

    if a.command == "ingest":
        _run_module("phase2_rag.ingestion.ingest", extra)
    elif a.command == "build-index":
        _run_module("phase2_rag.build_index", extra)
    elif a.command == "train-phase1":
        _run_module("phase1_transformers.training.train", extra)
    elif a.command == "build-sft":
        _run_module("phase3_peft.dataset.build_dataset", extra)
    elif a.command == "train-lora":
        _run_module("phase3_peft.training.train_lora", extra)
    elif a.command == "eval-retrieval":
        _run_module("phase2_rag.evaluation.eval_retrieval", extra)
    elif a.command == "benchmark":
        _run_module("phase2_rag.evaluation.run_benchmark", extra)
    elif a.command == "figures":
        _run_module("scripts.make_figures", extra)
    else:
        from phase2_rag.pipeline import Copilot

        cop = Copilot(use_rag=not a.no_rag, adapter=a.adapter)
        if a.command == "ask":
            if not a.question:
                ap.error("ask needs a question")
            _print_answer(cop.ask(a.question, a.top_k), a.json)
        else:
            print("Silicon Research Copilot - type a question, or 'exit'.")
            while True:
                try:
                    q = input("\n> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if q.lower() in ("exit", "quit"):
                    break
                if q:
                    _print_answer(cop.ask(q, a.top_k), False)


if __name__ == "__main__":
    main()
