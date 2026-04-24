"""
Google Gemini via the ``google-genai`` SDK.
"""

from __future__ import annotations

from google import genai
from google.genai import types

from doc_rag.generation.llm_client import ChatMessage


class GeminiLLMClient:
    """
    Maps OpenAI-style message lists (system / user / assistant) to Gemini ``contents``.

    System messages become ``system_instruction``; ``assistant`` maps to Gemini's ``model`` role.
    """

    def __init__(
        self,
        api_key: str | None,
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> None:
        key = (api_key or "").strip()
        if not key:
            raise ValueError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. "
                "Export it or add it to a `.env` file (see `.env.example`), "
                "or set LLM_PROVIDER=ollama to use a local model."
            )
        self._client = genai.Client(api_key=key)
        self._model_name = model
        self._temperature = temperature
        self._max_tokens = max_tokens

    def chat(self, messages: list[ChatMessage]) -> str:
        system_instruction: str | None = None
        conversation: list[ChatMessage] = []
        for m in messages:
            if m.role == "system":
                system_instruction = (
                    (system_instruction + "\n\n" if system_instruction else "") + m.content
                )
            else:
                conversation.append(m)

        if not conversation:
            raise ValueError("No user/assistant messages to send to Gemini.")

        last = conversation[-1]
        if last.role != "user":
            raise ValueError("Last message must be from the user for this RAG flow.")

        contents: list[types.Content] = []
        for m in conversation:
            if m.role == "user":
                gemini_role = "user"
            elif m.role == "assistant":
                gemini_role = "model"
            else:
                raise ValueError(f"Unsupported role for Gemini: {m.role}")
            contents.append(
                types.Content(
                    role=gemini_role,
                    parts=[types.Part.from_text(text=m.content)],
                )
            )

        response = self._client.models.generate_content(
            model=self._model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=self._temperature,
                max_output_tokens=self._max_tokens,
            ),
        )
        text = getattr(response, "text", None)
        return (text or "").strip()
