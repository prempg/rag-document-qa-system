"""
Dense embeddings via HuggingFace sentence-transformers (local inference).
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer


class HuggingFaceEmbedder:
    """Wraps a sentence-transformers model for encode / embed_query style API."""

    def __init__(self, model_name: str) -> None:
        self._model = SentenceTransformer(model_name)
        self.model_name = model_name

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Batch-encode documents; returns list of vectors."""
        if not texts:
            return []
        vecs = self._model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 32,
        )
        if isinstance(vecs, np.ndarray) and vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        return [row.astype(float).tolist() for row in np.atleast_2d(vecs)]

    def embed_query(self, text: str) -> list[float]:
        """Single query embedding."""
        v = self._model.encode(text, convert_to_numpy=True)
        return np.asarray(v, dtype=float).ravel().tolist()
