#!/bin/sh
# Remaining pipeline steps in order (used for the reported run).
set -e
python3 -m phase3_peft.training.train_lora > results/logs/lora_run.txt 2>&1
python3 -m phase2_rag.evaluation.run_benchmark --configs C1 C2 C3 > results/logs/benchmark_run.txt 2>&1
python3 -m phase2_rag.evaluation.eval_retrieval --ablation > results/logs/retrieval_run.txt 2>&1
python3 -m scripts.make_figures > results/logs/figures_run.txt 2>&1
python3 -m scripts.failure_analysis >> results/logs/figures_run.txt 2>&1
echo ALLDONE >> results/logs/figures_run.txt
