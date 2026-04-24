"""
Hybrid retrieval: combine dense vector search with BM25 (keyword) via RRF.
"""

from __future__ import annotations

from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from doc_rag.vectorstore.chroma_store import ChromaDocumentStore, RetrievedChunk


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = 60,
    top_n: int | None = None,
) -> list[tuple[str, float]]:
    """
    Merge multiple ranked ID lists using Reciprocal Rank Fusion.

    score(d) = sum_i 1 / (k + rank_i(d))
    """
    scores: dict[str, float] = {}
    for ids in ranked_lists:
        for rank, doc_id in enumerate(ids):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    ordered = sorted(scores.items(), key=lambda x: -x[1])
    if top_n is not None:
        ordered = ordered[:top_n]
    return ordered


@dataclass
class HybridRetriever:
    """
    Builds BM25 from all stored chunks and fuses with vector hits.
    """

    store: ChromaDocumentStore
    rrf_k: int
    vector_top_k: int
    bm25_top_k: int
    fusion_top_k: int

    def _build_bm25(
        self,
    ) -> tuple[BM25Okapi | None, list[str], dict[str, tuple[str, dict]]]:
        rows = self.store.get_all_documents_for_bm25()
        corpus_tokens: list[list[str]] = []
        ids_ordered: list[str] = []
        id_to_doc: dict[str, tuple[str, dict]] = {}
        for cid, doc, meta in rows:
            toks = _tokenize(doc)
            if not toks:
                continue
            ids_ordered.append(cid)
            corpus_tokens.append(toks)
            id_to_doc[cid] = (doc, meta)
        # rank_bm25 divides by len(idf); empty corpus or only whitespace chunks must skip BM25.
        if not corpus_tokens:
            return None, [], {}
        return BM25Okapi(corpus_tokens), ids_ordered, id_to_doc

    def retrieve(
        self,
        query: str,
        query_embedding: list[float],
        use_hybrid: bool = True,
    ) -> list[RetrievedChunk]:
        """
        Return top chunks by hybrid (RRF) or vector-only if use_hybrid is False.
        """
        vector_hits = self.store.query_similar(query_embedding, self.vector_top_k)
        if not use_hybrid:
            return vector_hits[: self.fusion_top_k]

        bm25, ids_ordered, id_to_doc = self._build_bm25()
        if bm25 is None or not ids_ordered:
            return vector_hits[: self.fusion_top_k]

        q_tokens = _tokenize(query)
        scores = bm25.get_scores(q_tokens)
        scored = sorted(zip(ids_ordered, scores, strict=True), key=lambda x: -x[1])
        bm25_ranked = [cid for cid, s in scored if s > 0][: self.bm25_top_k]
        if not bm25_ranked:
            bm25_ranked = [cid for cid, _ in scored[: self.bm25_top_k]]

        vector_ranked = [h.chunk_id for h in vector_hits]
        fused = reciprocal_rank_fusion(
            [vector_ranked, bm25_ranked],
            k=self.rrf_k,
            top_n=self.fusion_top_k,
        )
        fused_ids = {cid for cid, _ in fused}
        # Map vector hits first for exact distance; fill from id_to_doc
        by_id: dict[str, RetrievedChunk] = {h.chunk_id: h for h in vector_hits}
        for cid, doc_meta in id_to_doc.items():
            if cid in fused_ids and cid not in by_id:
                doc, meta = doc_meta
                by_id[cid] = RetrievedChunk(
                    text=doc,
                    source_file=str(meta.get("source_file", "")),
                    page_number=int(meta.get("page_number", 0)),
                    chunk_id=cid,
                    distance=None,
                )
        ordered_chunks: list[RetrievedChunk] = []
        for cid, _ in fused:
            if cid in by_id:
                ordered_chunks.append(by_id[cid])
        return ordered_chunks
