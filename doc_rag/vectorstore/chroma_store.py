"""
ChromaDB persistence: add chunks with embeddings and query by vector similarity.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from doc_rag.ingestion.chunking import TextChunk


@dataclass(frozen=True)
class RetrievedChunk:
    """Chunk returned from similarity search."""

    text: str
    source_file: str
    page_number: int
    chunk_id: str
    distance: float | None


COLLECTION_NAME = "document_chunks"


class ChromaDocumentStore:
    """
    Thin wrapper around a persistent Chroma collection.

    IDs are UUIDs; metadata holds source_file and page_number for UI citations.
    """

    def __init__(self, persist_directory: Path, embedding_dimension: int | None = None) -> None:
        persist_directory.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(persist_directory),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedding_dimension = embedding_dimension

    @property
    def collection(self):
        return self._collection

    def add_chunks(
        self,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> list[str]:
        """Insert chunks with precomputed embeddings. Returns assigned ids."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []
        for ch, emb in zip(chunks, embeddings, strict=True):
            cid = str(uuid.uuid4())
            ids.append(cid)
            documents.append(ch.text)
            metadatas.append(
                {
                    "source_file": ch.source_file,
                    "page_number": int(ch.page_number),
                    "chunk_index": int(ch.chunk_index),
                }
            )
        if ids:
            self._collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
        return ids

    def query_similar(
        self,
        query_embedding: list[float],
        n_results: int,
    ) -> list[RetrievedChunk]:
        """Vector similarity search (cosine via Chroma config)."""
        res = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        out: list[RetrievedChunk] = []
        ids_list = res.get("ids") or [[]]
        docs_list = res.get("documents") or [[]]
        meta_list = res.get("metadatas") or [[]]
        dist_list = res.get("distances") or [[]]
        for cid, doc, meta, dist in zip(
            ids_list[0],
            docs_list[0],
            meta_list[0],
            dist_list[0],
            strict=False,
        ):
            if doc is None:
                continue
            m = meta or {}
            out.append(
                RetrievedChunk(
                    text=doc,
                    source_file=str(m.get("source_file", "")),
                    page_number=int(m.get("page_number", 0)),
                    chunk_id=str(cid),
                    distance=float(dist) if dist is not None else None,
                )
            )
        return out

    def get_all_documents_for_bm25(self) -> list[tuple[str, str, dict[str, Any]]]:
        """
        Fetch all (id, document, metadata) for building a BM25 index.
        """
        col = self._collection
        result: list[tuple[str, str, dict[str, Any]]] = []
        batch_size = 500
        offset = 0
        while True:
            batch = col.get(
                include=["documents", "metadatas"],
                limit=batch_size,
                offset=offset,
            )
            ids = batch.get("ids") or []
            if not ids:
                break
            docs = batch.get("documents") or []
            metas = batch.get("metadatas") or []
            for i, cid in enumerate(ids):
                doc = docs[i] if i < len(docs) else ""
                meta = metas[i] if i < len(metas) else {}
                if doc:
                    result.append((str(cid), str(doc), dict(meta or {})))
            offset += len(ids)
            if len(ids) < batch_size:
                break
        return result

    def count(self) -> int:
        return self._collection.count()
