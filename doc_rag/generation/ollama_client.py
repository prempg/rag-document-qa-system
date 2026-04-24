"""
Local LLM via Ollama's HTTP API (``POST /api/chat``).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from doc_rag.generation.llm_client import ChatMessage


class OllamaLLMClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout_s: float = 120.0,
    ) -> None:
        base = (base_url or "").strip().rstrip("/")
        if not base:
            raise ValueError(
                "OLLAMA_BASE_URL is empty. Set it in `.env` (default: http://127.0.0.1:11434)."
            )
        model = (model or "").strip()
        if not model:
            raise ValueError("LLM_MODEL is empty. Set it to an Ollama model name (e.g. llama3.2:1b).")
        self._url = f"{base}/api/chat"
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout_s = timeout_s

    def chat(self, messages: list[ChatMessage]) -> str:
        ollama_msgs = [{"role": m.role, "content": m.content} for m in messages]
        payload: dict = {
            "model": self._model,
            "messages": ollama_msgs,
            "stream": False,
            "options": {
                "temperature": self._temperature,
                "num_predict": self._max_tokens,
            },
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self._url,
            data=body,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                data = json.load(resp)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            hint = ""
            if e.code == 404 and "not found" in detail.lower():
                hint = (
                    f" Install this model with: ollama pull {self._model}"
                    f" — or set LLM_MODEL to a tag from: ollama list"
                )
            if e.code == 500 and "system memory" in detail.lower():
                hint = (
                    " Try a smaller model in .env, e.g. LLM_MODEL=llama3.2:1b"
                    " (run: ollama pull llama3.2:1b), or close other apps to free RAM."
                )
            raise RuntimeError(f"Ollama HTTP {e.code}: {detail}{hint}") from e
        except urllib.error.URLError as e:
            reason = str(e.reason).lower()
            hint = ""
            if "refused" in reason or "10061" in reason:
                hint = (
                    " Start Ollama first: on Windows open **Ollama** from the Start menu (tray app), "
                    "or run `ollama serve` in a terminal and leave that window open."
                )
            raise RuntimeError(
                f"Cannot reach Ollama at {self._url!r}. Is the Ollama server running? ({e.reason}){hint}"
            ) from e

        msg = data.get("message") or {}
        content = (msg.get("content") or "").strip()
        return content
