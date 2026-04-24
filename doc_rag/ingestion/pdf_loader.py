"""
Extract text from PDF files with per-page provenance for citations.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class PageText:
    """One page of extracted text."""

    page_number: int  # 1-based for display
    text: str
    source_name: str


def extract_pages_from_pdf(
    file_bytes: bytes,
    source_name: str,
) -> list[PageText]:
    """
    Read a PDF from memory and return non-empty pages with metadata.

    Args:
        file_bytes: Raw PDF bytes.
        source_name: Logical document name (e.g. original filename).

    Returns:
        List of PageText entries; empty pages are skipped.
    """
    reader = PdfReader(BytesIO(file_bytes))
    pages: list[PageText] = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(PageText(page_number=i, text=text, source_name=source_name))
    return pages


def extract_pages_from_pdf_path(path: str | Path) -> list[PageText]:
    """Load PDF from disk."""
    p = Path(path)
    return extract_pages_from_pdf(p.read_bytes(), source_name=p.name)
