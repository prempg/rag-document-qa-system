"""
Split long documents into overlapping chunks suitable for embedding and retrieval.
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from doc_rag.ingestion.pdf_loader import PageText


@dataclass(frozen=True)
class TextChunk:
    """A chunk of text with citation metadata."""

    text: str
    source_file: str
    page_number: int
    chunk_index: int


def split_text_into_chunks(
    pages: list[PageText],
    chunk_size: int,
    chunk_overlap: int,
) -> list[TextChunk]:
    """
    Split page-level text into smaller chunks using recursive character splitting.

    Preserves page and file metadata on each chunk for source references.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[TextChunk] = []
    global_idx = 0
    for page in pages:
        parts = splitter.split_text(page.text)
        for part in parts:
            part = part.strip()
            if not part:
                continue
            chunks.append(
                TextChunk(
                    text=part,
                    source_file=page.source_name,
                    page_number=page.page_number,
                    chunk_index=global_idx,
                )
            )
            global_idx += 1
    return chunks
