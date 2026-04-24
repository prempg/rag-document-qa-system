"""
Application configuration loaded from environment variables.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Resolve `.env` next to project root (not only the process cwd).
_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT / ".env")


def _gemini_api_key() -> str | None:
    """Google AI Studio / Gemini API key; either env name is accepted."""
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


@dataclass(frozen=True)
class Settings:
    """Runtime settings for embedding model, vector store paths, and LLM (Ollama or Gemini)."""

    # Paths
    data_dir: Path
    chroma_persist_dir: Path

    # Embeddings (HuggingFace / sentence-transformers)
    embedding_model_name: str

    # Chunking
    chunk_size: int
    chunk_overlap: int

    # Retrieval
    vector_top_k: int
    bm25_top_k: int
    hybrid_top_k: int
    rrf_k: int  # RRF constant (typical 60)

    # LLM — ollama (default) or gemini
    llm_provider: str
    ollama_base_url: str
    gemini_api_key: str | None
    llm_model: str
    llm_temperature: float
    llm_max_tokens: int

    def llm_is_ready(self) -> bool:
        p = (self.llm_provider or "").strip().lower()
        if p == "gemini":
            return bool((self.gemini_api_key or "").strip())
        if p == "ollama":
            return bool((self.llm_model or "").strip() and (self.ollama_base_url or "").strip())
        return False

    @classmethod
    def from_env(cls) -> Settings:
        root = Path(os.getenv("RAG_DATA_DIR", "./data")).resolve()
        provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
        # Small Ollama default so low-RAM laptops work; use llama3 / mistral etc. if you have memory.
        default_model = "llama3.2:1b" if provider != "gemini" else "gemini-2.0-flash"
        return cls(
            data_dir=root,
            chroma_persist_dir=root / "chroma",
            embedding_model_name=os.getenv(
                "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            chunk_size=int(os.getenv("CHUNK_SIZE", "900")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
            vector_top_k=int(os.getenv("VECTOR_TOP_K", "8")),
            bm25_top_k=int(os.getenv("BM25_TOP_K", "8")),
            hybrid_top_k=int(os.getenv("HYBRID_TOP_K", "5")),
            rrf_k=int(os.getenv("RRF_K", "60")),
            llm_provider=provider,
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip(),
            gemini_api_key=_gemini_api_key(),
            llm_model=os.getenv("LLM_MODEL", default_model).strip(),
            llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
            llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "1024")),
        )


def get_settings() -> Settings:
    return Settings.from_env()
