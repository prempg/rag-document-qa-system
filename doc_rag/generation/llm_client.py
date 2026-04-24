"""
Shared LLM types. Concrete backends: ``GeminiLLMClient``, ``OllamaLLMClient`` (see ``llm_factory``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


class LLMClient(Protocol):
    """Anything that can run a multi-turn chat and return the assistant reply text."""

    def chat(self, messages: list[ChatMessage]) -> str: ...
