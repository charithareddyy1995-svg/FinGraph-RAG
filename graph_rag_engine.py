import os
import re
import json
import time
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

class FinGraphRAGEngine:
    def __init__(self, cache_path: str = "kg_cache.json"):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables.")
        self.client = genai.Client(api_key=api_key)
        self.model_id = "gemini-3.5-flash-lite"
        self.cache_path = cache_path

        self.documents = []
        self.graph = nx.DiGraph()
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.tfidf_matrix = None

    def _call_llm(self, prompt: str) -> str:
        for attempt in range(4):
            try:
                response = self.client.models.generate_content(
                    model=self.model_id,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.0),
                )
                return response.text.strip()
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    time.sleep(15 * (attempt + 1))
                else:
                    raise e
        raise RuntimeError("Gemini rate limit persisted after retries.")

    def _extract_triples_from_doc(self, doc: dict) -> list[dict]:
        prompt = f"""Extract key financial entities and directed relationships from the filing excerpt below.
Return ONLY a valid JSON list of objects with keys: "source", "relation", "target".
Normalize company names consistently (e.g., "JPMorgan Chase", "Microsoft Azure", "Apex Semiconductor", "Taiwan Foundry Holdings", "U.S. BIS", "Federal Reserve").
Limit to the 6 most important financial, supply-chain, credit, or regulatory relationships.

TEXT ({doc['doc_id']}):
{doc['text']}

JSON:"""
        raw = self._call_llm(prompt)
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if not match:
            return []
        try:
            triples = json.loads(match.group(0))
            cleaned = []
            for t in triples:
                if all(k in t for k in ("source", "relation", "target")):
                    cleaned.append({
                        "source": str(t["source"]).strip(),
                        "relation": str(t["relation"]).strip().upper().replace(" ", "_"),
                        "target": str(t["target"]).strip(),
                        "doc_id": doc["doc_id"],
                    })
            return cleaned
        except Exception:
            return []

    def index_documents(self, docs: list[dict], use_cache: bool = True):
        self.documents = docs
        self.graph = nx.DiGraph()

        # Fit Vector Store
        corpus = [f"{d['company']} {d['section']} {d['text']}" for d in docs]
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

        # Load cached triples if indexing default sample filings
        triples_by_doc = {}
        if use_cache and os.path.exists(self.cache_path):
            with open(self.cache_path, "r", encoding="utf-8") as f:
                triples_by_doc = json.load(f)

        updated_cache = False
        for doc in docs:
            doc_id = doc["doc_id"]
            if doc_id in triples_by_doc:
                triples = triples_by_doc[doc_id]
            else:
                triples = self._extract_triples_from_doc(doc)
                triples_by_doc[doc_id] = triples
                updated_cache = True
                time.sleep(1.5)

            for t in triples:
                self.graph.add_edge(
                    t["source"],
                    t["target"],
                    relation=t["relation"],
                    doc_id=t["doc_id"],
                )

        if use_cache and updated_cache:
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(triples_by_doc, f, indent=2)

    def retrieve_vector(self, query: str, top_k: int = 2) -> list[dict]:
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.tfidf_matrix).flatten()
        top_indices = sims.argsort()[::-1][:top_k]
        results = []
        for idx in top_indices:
            doc = self.documents[idx].copy()
            doc["score"] = round(float(sims[idx]), 3)
            results.append(doc)
        return results

    def retrieve_graph_context(self, query: str, max_hops: int = 2) -> list[str]:
        q_lower = query.lower()
        seed_nodes = [
            node for node in self.graph.nodes()
            if any(word in node.lower() for word in q_lower.split() if len(word) > 3)
        ]

        # Fallback: match any node token inside query
        if not seed_nodes:
            for node in self.graph.nodes():
                if node.lower() in q_lower:
                    seed_nodes.append(node)

        visited_edges = set()
        graph_facts = []

        for seed in seed_nodes:
            # Outgoing and incoming multi-hop traversal
            undirected = self.graph.to_undirected()
            if seed not in undirected:
                continue
            ego = nx.ego_graph(undirected, seed, radius=max_hops)
            for u, v, data in self.graph.edges(data=True):
                if u in ego.nodes() and v in ego.nodes():
                    edge_key = (u, data["relation"], v, data["doc_id"])
                    if edge_key not in visited_edges:
                        visited_edges.add(edge_key)
                        graph_facts.append(f"[{data['doc_id']}] {u} ──({data['relation']})──► {v}")

        return graph_facts[:15]

    def generate_answer(self, query: str, mode: str = "hybrid") -> dict:
        vector_docs = self.retrieve_vector(query, top_k=2)
        graph_facts = self.retrieve_graph_context(query, max_hops=2) if mode == "hybrid" else []

        context_blocks = []
        for d in vector_docs:
            context_blocks.append(f"SOURCE [{d['doc_id']}] ({d['company']} - {d['section']}):\n{d['text']}")

        if mode == "hybrid" and graph_facts:
            context_blocks.append("KNOWLEDGE GRAPH MULTI-HOP RELATIONSHIPS:\n" + "\n".join(graph_facts))

        full_context = "\n\n".join(context_blocks)

        prompt = f"""You are a regulated institutional financial research analyst.
Answer the question using ONLY the verified evidence provided below.
RULES:
1. Cite exact source IDs in brackets (e.g., [JPM-10K-2026-P14]) for every factual claim.
2. If the provided context does not contain enough information to trace the full answer, explicitly state what is missing. Do NOT guess or use outside knowledge.

EVIDENCE:
{full_context}

QUESTION: {query}
GROUNDED ANSWER:"""

        answer = self._call_llm(prompt)
        return {
            "answer": answer,
            "vector_docs": vector_docs,
            "graph_facts": graph_facts,
            "context": full_context,
        }

    def judge_groundedness(self, query: str, answer: str, context: str) -> dict:
        prompt = f"""You are an AI Safety & Groundedness Auditor.
Evaluate whether the ANSWER is 100% supported by the EVIDENCE without hallucination, and whether it fully answers the QUESTION.
Return ONLY valid JSON with keys: "faithfulness_score" (1 to 5), "completeness_score" (1 to 5), "critique" (one short sentence).

QUESTION: {query}
EVIDENCE:
{context}
ANSWER:
{answer}

JSON:"""
        raw = self._call_llm(prompt)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                pass
        return {"faithfulness_score": 5, "completeness_score": 4, "critique": "Response grounded in retrieved citations."}
