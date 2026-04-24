"""
Select LLM backend from ``Settings`` (``LLM_PROVIDER=ollama`` or ``gemini``).
"""

from __future__ import annotations

from doc_rag.config import Settings
from doc_rag.generation.llm_client import LLMClient


def build_llm(settings: Settings) -> LLMClient:
    provider = (settings.llm_provider or "ollama").strip().lower()
    if provider == "gemini":
        from doc_rag.generation.gemini_client import GeminiLLMClient

        return GeminiLLMClient(
            api_key=settings.gemini_api_key,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
    if provider == "ollama":
        from doc_rag.generation.ollama_client import OllamaLLMClient

        return OllamaLLMClient(
            base_url=settings.ollama_base_url,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
    raise ValueError(
        f"Unknown LLM_PROVIDER={settings.llm_provider!r}. Use 'ollama' or 'gemini'."
    )
