"""
High-level retrieval: embed query and delegate to hybrid or vector search.
"""

from __future__ import annotations

from doc_rag.embeddings.hf_embedder import HuggingFaceEmbedder
from doc_rag.retrieval.hybrid import HybridRetriever
from doc_rag.vectorstore.chroma_store import RetrievedChunk


class RAGRetriever:
    def __init__(self, embedder: HuggingFaceEmbedder, hybrid: HybridRetriever) -> None:
        self._embedder = embedder
        self._hybrid = hybrid

    def retrieve(self, query: str, use_hybrid: bool = True) -> list[RetrievedChunk]:
        q_emb = self._embedder.embed_query(query)
        return self._hybrid.retrieve(query, q_emb, use_hybrid=use_hybrid)
