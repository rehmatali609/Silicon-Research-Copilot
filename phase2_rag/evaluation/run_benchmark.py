"""Run the benchmark for configurations C1/C2/C3 and score them.

    python -m phase2_rag.evaluation.run_benchmark --configs C1 C2 C3
    python -m phase2_rag.evaluation.run_benchmark --score-only

Generations are cached in results/metrics/generations_<C>.jsonl (resumable);
scores go to results/metrics/benchmark_scores.{json,csv} and per-question CSVs.
A configuration whose adapter is missing is reported as NOT EVALUATED.
"""
from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

from common.config import load_config, resolve
from common.utils import get_logger, load_jsonl, save_json, set_seed
from phase2_rag.citation_validation.validator import extract_citations, split_sentences
from phase2_rag.evaluation import metrics as M
from phase2_rag.evaluation.benchmark import load_benchmark, resolve_gold

log = get_logger("benchmark", "benchmark.log")
REFUSAL_RE = re.compile(r"insufficient evidence|outside the scope|i (do not|don't) know|i'?m not sure|not sure|"
                        r"cannot (answer|provide|determine)|no information|not (provided|mentioned|available)|"
                        r"unable to (answer|provide|determine)|i don't have", re.I)


def gen_path(cid: str):
    return resolve(f"results/metrics/generations_{cid}.jsonl")


def generate(cid: str, questions: list[dict], ecfg: dict) -> None:
    from phase2_rag.pipeline import Copilot

    c = ecfg["configurations"][cid]
    if c["adapter"] and not (resolve(c["adapter"]) / "adapter_config.json").exists():
        log.warning("%s NOT EVALUATED: adapter %s missing", cid, c["adapter"])
        return
    path = gen_path(cid)
    done = {r["id"] for r in load_jsonl(path)} if path.exists() else set()
    cop = Copilot(use_rag=c["use_rag"], adapter=c["adapter"])
    with open(path, "a", encoding="utf-8") as fh:
        import json
        for q in questions:
            if q["id"] in done:
                continue
            set_seed(0)
            a = cop.ask(q["question"]).to_dict()
            a["id"] = q["id"]
            a["config_id"] = cid
            fh.write(json.dumps(a, ensure_ascii=False) + "\n")
            fh.flush()
            log.info("%s %s status=%s %.1fs", cid, q["id"], a["status"], a["latency"].get("total_s", 0))


class NLIJudge:
    """Sentence-level entailment with a cross-encoder NLI model (automated faithfulness)."""

    def __init__(self, model_name: str) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.ent = labels["entailment"]

    def entail_prob(self, premises: list[str], hypothesis: str) -> float:
        import torch

        enc = self.tok(premises, [hypothesis] * len(premises), truncation="only_first", max_length=512,
                       padding=True, return_tensors="pt")
        with torch.no_grad():
            p = torch.softmax(self.model(**enc).logits, -1)[:, self.ent]
        return float(p.max())

    def support(self, answer: str, premises: list[str], thr: float) -> float | None:
        sents = [re.sub(r"\[[^\]]*\]", "", s).strip() for s in split_sentences(answer)]
        sents = [s for s in sents if len(s) > 10 and not s.startswith("Warning") and not s.startswith("Note")]
        if not sents or not premises:
            return None
        return float(np.mean([self.entail_prob(premises, s) >= thr for s in sents]))


def score(questions: list[dict], ecfg: dict, cids: list[str]) -> pd.DataFrame:
    rcfg = load_config("rag")
    chunks = load_jsonl(f"{rcfg['corpus']['processed_dir']}/chunks.jsonl")
    by_id = {c["chunk_id"]: c for c in chunks}
    gold = resolve_gold(questions, chunks)
    qmap = {q["id"]: q for q in questions}
    judge = NLIJudge(ecfg["nli_model"])
    thr = ecfg["faithfulness_entail_threshold"]
    rows = []
    for cid in cids:
        p = gen_path(cid)
        if not p.exists():
            continue
        for g in load_jsonl(p):
            q = qmap[g["id"]]
            ans_text = g["raw_answer"] if g["status"] in ("answered", "no_rag") else ""
            refused = g["status"] in ("insufficient_evidence", "out_of_domain") or \
                (g["status"] == "no_rag" and bool(REFUSAL_RE.search(g["answer"])))
            row = {"config": cid, "id": q["id"], "category": q["category"], "status": g["status"],
                   "refused": refused, "latency_s": g["latency"].get("total_s"),
                   "new_tokens": g["latency"].get("new_tokens")}
            if q["answerable"]:
                row["rougeL_f"] = M.rouge_l(re.sub(r"\[[^\]]*\]", "", ans_text), q["reference_answer"])["f"] if ans_text else 0.0
                row["key_fact_recall"] = M.key_fact_recall(ans_text, q["key_facts"]) if ans_text else 0.0
                gold_prem = [by_id[c]["text"] for c in gold[q["id"]]]
                row["gold_support"] = judge.support(ans_text, gold_prem, thr) if ans_text else None
                if g["status"] == "answered":
                    ctx_prem = [e["text"] for e in g["evidence"]]
                    row["faithfulness"] = judge.support(ans_text, ctx_prem, thr)
                    cited = g["citation"]["cited"]
                    valid = g["citation"]["valid"]
                    row["has_citation"] = bool(valid)
                    row["format_ok"] = bool(g["citation"]["format_ok"])
                    row["citation_validity"] = len(valid) / len(cited) if cited else None
                    row["citation_gold_paper_precision"] = (sum(by_id[c]["paper_id"] in q["gold_papers"] for c in valid)
                                                            / len(valid)) if valid else None
                    gsec = {(by_id[c]["paper_id"], by_id[c]["section"]) for c in gold[q["id"]]}
                    row["citation_gold_section_precision"] = (sum((by_id[c]["paper_id"], by_id[c]["section"]) in gsec
                                                                  for c in valid) / len(valid)) if valid else None
                    row["claims_supported"] = float(np.mean([c["supported"] for c in g["claims"]])) if g["claims"] else None
                    row["cross_paper_conflation"] = bool(valid) and q["category"] == "single" and \
                        any(by_id[c]["paper_id"] not in q["gold_papers"] for c in valid)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(resolve("results/metrics/benchmark_per_question.csv"), index=False)
    return df


def summarise(df: pd.DataFrame, ecfg: dict) -> list[dict]:
    out = []
    for cid, d in df.groupby("config"):
        a = d[d.category.isin(["single", "comparison"])]
        ins, ood = d[d.category == "insufficient"], d[d.category == "out_of_domain"]
        ansd = a[a.status == "answered"] if cid != "C1" else a
        s = {"config": cid, "name": ecfg["configurations"][cid]["name"], "n_questions": int(len(d)),
             "answer_rate_answerable": float((~a.refused).mean()),
             "false_refusal_rate": float(a.refused.mean()),
             "insufficient_abstention_rate": float(ins.refused.mean()) if len(ins) else None,
             "ood_refusal_rate": float(ood.refused.mean()) if len(ood) else None,
             "rougeL_f": float(a.rougeL_f.mean()), "key_fact_recall": float(a.key_fact_recall.mean()),
             "gold_support": float(a.gold_support.dropna().mean()) if a.gold_support.notna().any() else None,
             "latency_mean_s": float(d.latency_s.mean()), "latency_p50_s": float(d.latency_s.median()),
             "latency_answerable_mean_s": float(a.latency_s.mean())}
        if cid != "C1":
            s.update({
                "faithfulness": float(ansd.faithfulness.dropna().mean()) if "faithfulness" in ansd else None,
                "format_compliance": float(ansd.format_ok.fillna(False).astype(float).mean()) if len(ansd) else None,
                "has_valid_citation": float(ansd.has_citation.fillna(False).astype(float).mean()) if len(ansd) else None,
                "citation_validity": float(ansd.citation_validity.dropna().mean()) if ansd.citation_validity.notna().any() else None,
                "citation_gold_paper_precision": float(ansd.citation_gold_paper_precision.dropna().mean()) if ansd.citation_gold_paper_precision.notna().any() else None,
                "citation_gold_section_precision": float(ansd.citation_gold_section_precision.dropna().mean()) if ansd.citation_gold_section_precision.notna().any() else None,
                "claims_supported": float(ansd.claims_supported.dropna().mean()) if ansd.claims_supported.notna().any() else None,
                "cross_paper_conflation_rate": float(ansd.cross_paper_conflation.fillna(False).astype(float).mean()) if len(ansd) else None,
            })
        out.append(s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["C1", "C2", "C3"])
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    ecfg = load_config("eval")
    qs = load_benchmark()
    if not a.score_only:
        for cid in a.configs:
            generate(cid, qs, ecfg)
    df = score(qs, ecfg, ["C1", "C2", "C3"])
    summ = summarise(df, ecfg)
    evaluated = {s["config"] for s in summ}
    for cid in ("C1", "C2", "C3"):
        if cid not in evaluated:
            summ.append({"config": cid, "name": ecfg["configurations"][cid]["name"], "status": "NOT EVALUATED"})
    save_json(summ, "results/metrics/benchmark_scores.json")
    pd.DataFrame(summ).to_csv(resolve("results/metrics/benchmark_scores.csv"), index=False)
    print(pd.DataFrame(summ).T.to_string())


if __name__ == "__main__":
    main()
