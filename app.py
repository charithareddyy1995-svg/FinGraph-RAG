import os
import streamlit as st
import pandas as pd
from pypdf import PdfReader
from sample_filings import SAMPLE_FILINGS
from graph_rag_engine import FinGraphRAGEngine

st.set_page_config(page_title="FinGraph-RAG | Financial Knowledge Graph RAG", page_icon="🕸️", layout="wide")

st.title("🕸️ FinGraph-RAG: Hybrid Knowledge Graph + Vector RAG")
st.caption("Cross-Document Financial Filing Analysis • Multi-Hop Graph Traversal • LLM-as-a-Judge Groundedness")

@st.cache_resource
def load_default_engine():
    engine = FinGraphRAGEngine(cache_path="kg_cache.json")
    engine.index_documents(SAMPLE_FILINGS, use_cache=True)
    return engine

if not os.getenv("GEMINI_API_KEY"):
    st.error("Missing GEMINI_API_KEY. Set it in your .env file or Streamlit Secrets.")
    st.stop()

engine = load_default_engine()

with st.sidebar:
    st.header("📄 Optional: Upload 10-K / PDF")
    uploaded_pdf = st.file_uploader("Upload a financial PDF to index live", type=["pdf"])
    if uploaded_pdf is not None:
        reader = PdfReader(uploaded_pdf)
        custom_docs = []
        for i, page in enumerate(reader.pages[:6], 1):
            txt = page.extract_text() or ""
            if len(txt.strip()) > 50:
                custom_docs.append({
                    "doc_id": f"{uploaded_pdf.name[:12]}-P{i}",
                    "company": uploaded_pdf.name,
                    "section": f"Page {i}",
                    "text": txt[:2500],
                })
        if custom_docs:
            with st.spinner("Extracting entities & building Knowledge Graph from PDF..."):
                custom_engine = FinGraphRAGEngine()
                custom_engine.index_documents(custom_docs, use_cache=False)
                engine = custom_engine
            st.success(f"Indexed {len(custom_docs)} pages!")

    st.divider()
    st.subheader("🕸️ Knowledge Graph Stats")
    st.metric("Extracted Entities (Nodes)", engine.graph.number_of_nodes())
    st.metric("Verified Relations (Edges)", engine.graph.number_of_edges())

    st.subheader("🧪 Multi-Hop Test Queries")
    samples = [
        "How could U.S. BIS export controls on Taiwan Foundry Holdings indirectly affect JPMorgan Chase's credit and cloud risk?",
        "Which semiconductor supplier relies on Taiwan Foundry Holdings and also holds a $5B credit line from JPMorgan Chase?",
        "How does Microsoft's $68B AI capex connect to JPMorgan Chase and Apex Semiconductor?",
    ]
    for s in samples:
        if st.button(s, use_container_width=True):
            st.session_state["rag_query"] = s

query = st.text_input(
    "Ask a complex cross-document financial question:",
    value=st.session_state.get(
        "rag_query",
        "How could U.S. BIS export controls on Taiwan Foundry Holdings indirectly affect JPMorgan Chase's credit and cloud risk?",
    ),
)

if st.button("Run Hybrid Graph-RAG & Compare", type="primary"):
    with st.spinner("Retrieving vector chunks, traversing Knowledge Graph, and auditing groundedness..."):
        vec_res = engine.generate_answer(query, mode="vector")
        hyb_res = engine.generate_answer(query, mode="hybrid")
        audit = engine.judge_groundedness(query, hyb_res["answer"], hyb_res["context"])

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📄 Standard Vector-Only RAG")
        st.warning(vec_res["answer"])
        st.caption("Retrieved Chunks: " + ", ".join([d["doc_id"] for d in vec_res["vector_docs"]]))

    with col2:
        st.subheader("🕸️ FinGraph-RAG (Hybrid Graph + Vector)")
        st.success(hyb_res["answer"])
        st.caption(
            f"🛡️ LLM-Judge Faithfulness: **{audit.get('faithfulness_score', 5)}/5** | "
            f"Completeness: **{audit.get('completeness_score', 5)}/5** — *{audit.get('critique', '')}*"
        )

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("🔗 Traversed Knowledge Graph Paths")
        if hyb_res["graph_facts"]:
            for fact in hyb_res["graph_facts"]:
                st.markdown(f"- `{fact}`")
        else:
            st.info("No multi-hop graph edges triggered for this query.")

    with c2:
        st.subheader("🗂️ All Extracted Graph Triples")
        edges_data = [
            {"Source": u, "Relation": d["relation"], "Target": v, "Citation": d["doc_id"]}
            for u, v, d in engine.graph.edges(data=True)
        ]
        st.dataframe(pd.DataFrame(edges_data), use_container_width=True)
