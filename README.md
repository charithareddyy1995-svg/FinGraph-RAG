# 🕸️ FinGraph-RAG: Hybrid Knowledge Graph + Vector RAG for Financial Filings

🔗 **Live Interactive Demo:** [Launch FinGraph-RAG App](https://fingraph-rag.streamlit.app/)

**FinGraph-RAG** is a hybrid Retrieval-Augmented Generation (RAG) system designed for cross-document financial analysis on 10-K and 20-F regulatory filings. By combining **Knowledge Graph multi-hop traversal (`NetworkX`)** with **TF-IDF cosine similarity retrieval** and an **LLM-as-a-Judge groundedness auditor**, it uncovers hidden counterparty, supply-chain, and credit dependencies that standard vector-only RAG misses.

## 🏗️ System Architecture

**10-K / PDF Filings** ➔ **Dual Indexing** *(LLM Entity-Relation Extraction into NetworkX Graph + TF-IDF Vector Store)* ➔ **Hybrid 2-Hop Retrieval** ➔ **Citation-Grounded Financial Synthesis** ➔ **LLM-as-a-Judge Faithfulness Audit**

## ✨ Core Capabilities

* **Automated Knowledge Graph Construction:** Extracts normalized financial entities and directed relationships (`RELIES_ON_CLOUD`, `CREDIT_FACILITY`, `WAFER_SUPPLIER`, `REGULATED_BY`) with exact document citations.
* **2-Hop Ego-Graph Traversal (`NetworkX`):** Connects indirect risks across multiple corporate filings (e.g., tracing U.S. BIS export controls on Taiwan Foundry through Apex Semiconductor and Microsoft Azure to JPMorgan Chase).
* **Side-by-Side Ablation UI:** Compares **Standard Vector-Only RAG** against **FinGraph-RAG (Hybrid)** in real time, exposing traversed graph paths and extracted triples.
* **LLM-as-a-Judge Groundedness Guardrail:** Scores every generated response on Faithfulness (1–5) and Completeness (1–5) against retrieved evidence to prevent financial hallucinations.
* **Live PDF Ingestion:** Supports uploading custom corporate 10-K or annual report PDFs for on-the-fly graph extraction and querying.

## 📊 Experimental Benchmark Results

Evaluated head-to-head against a Vector-Only RAG baseline across multi-hop financial reasoning queries (`evaluate_rag.py` — 23 extracted entities, 24 verified relationships):

| Metric | Vector-Only RAG (Baseline) | FinGraph-RAG (Hybrid) | Improvement |
| :--- | :--- | :--- | :--- |
| **Multi-Hop Entity Recall** | 86.7% | **100.0%** | **+13.3%** |
| **LLM-Judge Faithfulness Score** | 5.00 / 5.0 | **5.00 / 5.0** | Zero Hallucinations |
| **Cross-Document 3-Hop Queries** | 67.0% | **100.0%** | **+33.0%** |

## 🚀 Run Locally

    git clone https://github.com
    cd FinGraph-RAG
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt

Create a `.env` file in the root directory with `GEMINI_API_KEY=your_gemini_api_key_here`, then run:

    python evaluate_rag.py
    streamlit run app.py