"""
Streamlit demo UI for the RAG Compliance & Risk Assistant.

Run locally:
    streamlit run app/streamlit_app.py

This talks to the pipeline directly (no separate API server required),
which keeps the demo to a single command for anyone reviewing the repo.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from src.rag.pipeline import CompliancePipeline

st.set_page_config(page_title="Compliance & Risk RAG Assistant", page_icon="🛡️", layout="centered")

st.title("🛡️ Compliance & Risk Assistant")
st.caption(
    "RAG-based Q&A over AML / KYC / Model Risk policy documents — with citation "
    "grounding and AML-aware guardrails. Demo dataset only, not real regulatory content."
)


@st.cache_resource(show_spinner="Loading index and embedding model...")
def load_pipeline():
    return CompliancePipeline.from_index()


with st.sidebar:
    st.header("About")
    st.write(
        "This assistant answers questions **only** from the sample AML, KYC, and "
        "Model Risk policy documents included in this repo. It will not answer "
        "off-topic questions, and every answer is grounded with inline citations."
    )
    st.markdown("**Try asking:**")
    st.markdown(
        "- How often must High risk customers be reviewed?\n"
        "- What is the FINTRAC filing deadline for an STR?\n"
        "- What guardrails are required for LLM-based risk explanations?\n"
        "- What's the weather today? *(should be refused - off topic)*"
    )

question = st.text_input("Ask a compliance/risk policy question:")

if st.button("Ask", type="primary") and question:
    try:
        pipeline = load_pipeline()
    except FileNotFoundError:
        st.error("Index not found. Run `python scripts/build_index.py` first, then restart this app.")
        st.stop()

    with st.spinner("Retrieving relevant policy sections and generating an answer..."):
        result = pipeline.answer(question)

    if result.blocked:
        st.warning(result.answer)
        with st.expander("Why was this blocked?"):
            st.write(result.block_reason)
    else:
        st.markdown("### Answer")
        st.write(result.answer)

        if result.warnings:
            for w in result.warnings:
                st.info(w)

        if result.citations:
            st.markdown("### Sources")
            for c in result.citations:
                st.markdown(f"- **{c['document']}** — {c['section']} " f"(relevance: {c['relevance_score']})")
