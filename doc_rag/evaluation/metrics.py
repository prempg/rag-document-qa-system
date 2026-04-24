"""
Lightweight, non-LLM-judge metrics for debugging RAG quality in the UI or logs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from doc_rag.vectorstore.chroma_store import RetrievedChunk


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


@dataclass(frozen=True)
class RetrievalQualityReport:
    """Heuristic signals; use for dashboards, not formal benchmarking."""

    num_chunks: int
    avg_chunk_chars: float
    query_token_overlap_mean: float
    context_chars: int


def score_retrieval_quality(
    query: str,
    chunks: list[RetrievedChunk],
) -> RetrievalQualityReport:
    """
    Compute simple overlap between query tokens and each retrieved chunk.

    Higher mean overlap often correlates with more on-topic retrieval (rough heuristic).
    """
    if not chunks:
        return RetrievalQualityReport(
            num_chunks=0,
            avg_chunk_chars=0.0,
            query_token_overlap_mean=0.0,
            context_chars=0,
        )
    q = _tokens(query)
    overlaps: list[float] = []
    lengths: list[int] = []
    for ch in chunks:
        lengths.append(len(ch.text))
        ct = _tokens(ch.text)
        if not q:
            overlaps.append(0.0)
        else:
            overlaps.append(len(q & ct) / max(len(q), 1))
    context_chars = sum(lengths)
    return RetrievalQualityReport(
        num_chunks=len(chunks),
        avg_chunk_chars=sum(lengths) / len(lengths),
        query_token_overlap_mean=sum(overlaps) / len(overlaps),
        context_chars=context_chars,
    )


def answer_uses_context_heuristic(answer: str, chunks: list[RetrievedChunk]) -> float:
    """
    Fraction of significant answer tokens that appear in any chunk (0–1).

    Very rough proxy for "grounded in context"; not a substitute for human eval.
    """
    at = _tokens(answer)
    if not at:
        return 1.0
    corpus = _tokens(" ".join(c.text for c in chunks))
    hits = sum(1 for t in at if t in corpus)
    return hits / len(at)
