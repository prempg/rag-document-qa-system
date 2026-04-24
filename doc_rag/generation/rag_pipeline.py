"""
Grounded answer generation: strict context-only instructions to limit hallucination.
"""

from __future__ import annotations

from dataclasses import dataclass

from doc_rag.generation.llm_client import ChatMessage, LLMClient
from doc_rag.vectorstore.chroma_store import RetrievedChunk


@dataclass(frozen=True)
class SourceRef:
    source_file: str
    page_number: int
    excerpt: str


@dataclass(frozen=True)
class RAGResult:
    answer: str
    sources: list[SourceRef]
    context_used: str


SYSTEM_PROMPT = """You are a precise assistant for internal company documents.
Answer ONLY using the provided CONTEXT. If the context does not contain enough information, say you cannot find the answer in the uploaded documents and suggest what is missing.
Do not invent facts, figures, or policies. Quote or paraphrase closely from context when helpful.
Keep answers concise unless the user asks for detail."""


def _format_context(chunks: list[RetrievedChunk]) -> str:
    parts: list[str] = []
    for i, ch in enumerate(chunks, start=1):
        parts.append(
            f"[{i}] (Source: {ch.source_file}, page {ch.page_number})\n{ch.text}"
        )
    return "\n\n".join(parts)


def _sources_from_chunks(chunks: list[RetrievedChunk]) -> list[SourceRef]:
    seen: set[tuple[str, int]] = set()
    out: list[SourceRef] = []
    for ch in chunks:
        key = (ch.source_file, ch.page_number)
        if key in seen:
            continue
        seen.add(key)
        excerpt = ch.text[:280] + ("…" if len(ch.text) > 280 else "")
        out.append(
            SourceRef(
                source_file=ch.source_file,
                page_number=ch.page_number,
                excerpt=excerpt,
            )
        )
    return out


class RAGPipeline:
    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def answer(
        self,
        user_question: str,
        retrieved: list[RetrievedChunk],
        chat_history: list[ChatMessage] | None = None,
    ) -> RAGResult:
        context = _format_context(retrieved)
        history = chat_history or []
        user_block = f"""CONTEXT:
{context}

QUESTION:
{user_question}"""

        messages = [ChatMessage(role="system", content=SYSTEM_PROMPT)]
        for m in history:
            messages.append(m)
        messages.append(ChatMessage(role="user", content=user_block))

        answer = self._llm.chat(messages)
        return RAGResult(
            answer=answer,
            sources=_sources_from_chunks(retrieved),
            context_used=context,
        )
