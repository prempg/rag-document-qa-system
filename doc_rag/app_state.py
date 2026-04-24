"""
Shared wiring: settings, embedder, store, retriever, RAG pipeline (cached per process).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from doc_rag.config import Settings, get_settings
from doc_rag.embeddings.hf_embedder import HuggingFaceEmbedder
from doc_rag.generation.llm_factory import build_llm
from doc_rag.generation.rag_pipeline import RAGPipeline
from doc_rag.ingestion.chunking import split_text_into_chunks
from doc_rag.ingestion.pdf_loader import extract_pages_from_pdf
from doc_rag.retrieval.hybrid import HybridRetriever
from doc_rag.retrieval.retriever import RAGRetriever
from doc_rag.vectorstore.chroma_store import ChromaDocumentStore


@lru_cache(maxsize=1)
def _embedder(model_name: str) -> HuggingFaceEmbedder:
    return HuggingFaceEmbedder(model_name)


@lru_cache(maxsize=1)
def _store(persist_dir: str) -> ChromaDocumentStore:
    return ChromaDocumentStore(persist_directory=Path(persist_dir))


def get_embedder(settings: Settings | None = None) -> HuggingFaceEmbedder:
    s = settings or get_settings()
    return _embedder(s.embedding_model_name)


def get_store(settings: Settings | None = None) -> ChromaDocumentStore:
    s = settings or get_settings()
    return _store(str(s.chroma_persist_dir))


def get_retriever(settings: Settings | None = None) -> RAGRetriever:
    s = settings or get_settings()
    embedder = get_embedder(s)
    store = get_store(s)
    hybrid = HybridRetriever(
        store=store,
        rrf_k=s.rrf_k,
        vector_top_k=s.vector_top_k,
        bm25_top_k=s.bm25_top_k,
        fusion_top_k=s.hybrid_top_k,
    )
    return RAGRetriever(embedder, hybrid)


def get_rag_pipeline(settings: Settings | None = None) -> RAGPipeline:
    s = settings or get_settings()
    return RAGPipeline(build_llm(s))


def ingest_pdf_bytes(
    file_bytes: bytes,
    filename: str,
    settings: Settings | None = None,
) -> tuple[int, int]:
    """
    Extract, chunk, embed, and persist one PDF. Returns (num_pages, num_chunks).
    """
    s = settings or get_settings()
    pages = extract_pages_from_pdf(file_bytes, source_name=filename)
    chunks = split_text_into_chunks(pages, s.chunk_size, s.chunk_overlap)
    if not chunks:
        return (len(pages), 0)
    embedder = get_embedder(s)
    store = get_store(s)
    embs = embedder.embed_documents([c.text for c in chunks])
    store.add_chunks(chunks, embs)
    return (len(pages), len(chunks))
