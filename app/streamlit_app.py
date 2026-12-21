"""Streamlit demo UI.   Run:  streamlit run app/streamlit_app.py

Lets the user pick Base RAG (C2) or LoRA RAG (C3) and top-k, then shows the
grounded answer, validated citations, claim-level verification and the
retrieved evidence with similarity scores.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from common.config import load_config, resolve
from phase2_rag.pipeline import Copilot

st.set_page_config(page_title="Silicon Research Copilot", layout="wide")
st.title("Silicon Research Copilot")
st.caption("Grounded Q&A over 16 research papers on RISC-V, processor verification, ML for EDA, VLSI placement and "
           "hardware accelerators. It summarises literature; it does not run verification, placement or EDA tools.")

eval_cfg = load_config("eval")
adapter = eval_cfg["configurations"]["C3"]["adapter"]
has_adapter = (resolve(adapter) / "adapter_config.json").exists()
options = ["Base LLM + RAG (C2)"] + (["LoRA LLM + RAG (C3)"] if has_adapter else [])
with st.sidebar:
    choice = st.radio("Model", options)
    top_k = st.slider("top-k passages", 1, 8, load_config("rag")["retrieval"]["top_k"])
    if not has_adapter:
        st.info("No LoRA adapter found - run `python main.py train-lora` to enable C3.")


@st.cache_resource(show_spinner="Loading models...")
def get_copilot(use_adapter: bool) -> Copilot:
    return Copilot(use_rag=True, adapter=adapter if use_adapter else None)


examples = ["What reward does the reinforcement-learning chip placement agent receive?",
            "Compare the dataflow of Eyeriss with the dataflow of the TPU systolic array.",
            "Which EDA company was founded first?",
            "Who won the 2018 FIFA World Cup?"]
q = st.text_input("Question", value=st.session_state.get("q", ""))
cols = st.columns(len(examples))
for c, ex in zip(cols, examples):
    if c.button(ex[:40] + "...", help=ex):
        st.session_state["q"] = ex
        st.rerun()

if q:
    cop = get_copilot(choice.startswith("LoRA"))
    with st.spinner("Retrieving and generating..."):
        ans = cop.ask(q, top_k)
    badge = {"answered": "green", "insufficient_evidence": "orange", "out_of_domain": "red"}.get(ans.status, "gray")
    st.markdown(f"**Status:** :{badge}[{ans.status}]  |  latency {ans.latency.get('total_s', 0):.1f}s")
    st.markdown(ans.answer)
    if ans.citation:
        c = ans.citation
        st.write(f"Citations - valid: `{c['valid']}`, removed as invalid: `{c['invalid']}`, format OK: {c['format_ok']}")
    if ans.claims:
        st.subheader("Claim-level verification")
        st.dataframe(pd.DataFrame(ans.claims)[["sentence", "cited", "best_similarity", "supported"]], width="stretch")
    if ans.evidence:
        st.subheader("Retrieved evidence")
        for e in ans.evidence:
            with st.expander(f"{e['chunk_id']} | {e['paper_id']} | {e['section'][:50]} | p.{e['page_start']} | "
                             f"cosine {e['dense_score']:.3f}"):
                st.caption(e["title"])
                st.write(e["text"])
    st.caption(f"Gate scores: {ans.scores}")
