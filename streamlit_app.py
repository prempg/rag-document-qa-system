"""
Streamlit UI: upload PDFs, chat with memory, hybrid search toggle, sources and metrics.
Run: streamlit run streamlit_app.py
"""

from __future__ import annotations

import streamlit as st

from doc_rag.app_state import (
    get_rag_pipeline,
    get_retriever,
    get_settings,
    get_store,
    ingest_pdf_bytes,
)
from doc_rag.evaluation.metrics import answer_uses_context_heuristic, score_retrieval_quality
from doc_rag.generation.llm_client import ChatMessage
from doc_rag.generation.rag_pipeline import RAGResult

st.set_page_config(page_title="Document RAG Assistant", layout="wide")


def _init_session() -> None:
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    if "display_messages" not in st.session_state:
        st.session_state.display_messages = []


def _chat_history_for_llm() -> list[ChatMessage]:
    return [ChatMessage(role=m["role"], content=m["content"]) for m in st.session_state.chat_messages]


def main() -> None:
    _init_session()
    settings = get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)

    st.title("Enterprise document assistant")
    st.caption(
        "Upload PDFs, ask questions. Answers use retrieved context only to reduce hallucinations."
    )

    with st.sidebar:
        st.header("Corpus")
        store = get_store(settings)
        st.metric("Indexed chunks", store.count())
        use_hybrid = st.toggle("Hybrid search (vector + BM25)", value=True)
        show_metrics = st.toggle("Show retrieval metrics", value=True)
        st.divider()
        st.subheader("Upload PDF")
        uploaded = st.file_uploader("PDF files", type=["pdf"], accept_multiple_files=True)
        if uploaded and st.button("Ingest uploaded files", type="primary"):
            progress = st.progress(0.0, text="Ingesting…")
            total = len(uploaded)
            for i, f in enumerate(uploaded):
                raw = f.getvalue()
                pages, nchunks = ingest_pdf_bytes(raw, f.name, settings)
                progress.progress((i + 1) / total, text=f"Done: {f.name} ({nchunks} chunks)")
            st.success(f"Ingested {total} file(s). Chunk count: {store.count()}")
            st.rerun()

        st.divider()
        st.markdown("**Environment**")
        st.caption(f"Embedding model: `{settings.embedding_model_name}`")
        st.caption(f"LLM provider: `{settings.llm_provider}` · model: `{settings.llm_model}`")
        if settings.llm_provider == "ollama":
            st.caption(f"Ollama URL: `{settings.ollama_base_url}`")
        if not settings.llm_is_ready():
            if settings.llm_provider == "gemini":
                st.error("Set `GEMINI_API_KEY` or `GOOGLE_API_KEY` in `.env` for answers.")
            else:
                st.error("Set `LLM_MODEL` (and `OLLAMA_BASE_URL` if not local) in `.env`.")

    col_chat, col_ctx = st.columns([1.1, 0.9])

    with col_chat:
        st.subheader("Conversation")
        for msg in st.session_state.display_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    with st.expander("Sources"):
                        for s in msg["sources"]:
                            st.markdown(
                                f"- **{s['source_file']}** — page {s['page_number']}\n"
                                f"  > {s['excerpt']}"
                            )
                if msg.get("metrics") and show_metrics:
                    st.caption(msg["metrics"])

        prompt = st.chat_input("Ask about your documents…")
        if prompt:
            st.session_state.display_messages.append({"role": "user", "content": prompt})

            retriever = get_retriever(settings)
            retrieved = retriever.retrieve(prompt, use_hybrid=use_hybrid)
            report = score_retrieval_quality(prompt, retrieved)
            metrics_str = (
                f"Chunks: {report.num_chunks} · "
                f"avg overlap: {report.query_token_overlap_mean:.2f} · "
                f"context chars: {report.context_chars}"
            )

            if not settings.llm_is_ready():
                assistant_text = (
                    "LLM is not configured. For Ollama: run `ollama serve`, pull a model "
                    "(`ollama pull llama3.2`), and set `LLM_MODEL` in `.env`. "
                    "For Gemini: set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY`. "
                    "Retrieval still ran; see sidebar."
                )
                sources_payload = []
            elif not retrieved:
                assistant_text = (
                    "No chunks in the index yet. Upload a PDF using the sidebar."
                )
                sources_payload = []
            else:
                try:
                    pipeline = get_rag_pipeline(settings)
                    history = _chat_history_for_llm()
                    result: RAGResult = pipeline.answer(prompt, retrieved, chat_history=history)
                    assistant_text = result.answer
                    overlap_ans = answer_uses_context_heuristic(assistant_text, retrieved)
                    metrics_str += f" · answer↔context token overlap: {overlap_ans:.2f}"
                    sources_payload = [
                        {
                            "source_file": s.source_file,
                            "page_number": s.page_number,
                            "excerpt": s.excerpt,
                        }
                        for s in result.sources
                    ]
                    st.session_state.chat_messages.append(
                        {"role": "user", "content": prompt}
                    )
                    st.session_state.chat_messages.append(
                        {"role": "assistant", "content": assistant_text}
                    )
                except Exception as e:  # noqa: BLE001
                    assistant_text = f"LLM error: {e}"
                    sources_payload = []

            st.session_state.display_messages.append(
                {
                    "role": "assistant",
                    "content": assistant_text,
                    "sources": sources_payload,
                    "metrics": metrics_str if show_metrics else None,
                }
            )
            st.rerun()

    with col_ctx:
        st.subheader("How it works")
        st.markdown(
            """
            1. **Ingest** — PDF text is split into overlapping chunks and embedded (HuggingFace).
            2. **Store** — Vectors live in **ChromaDB** on disk under `./data/chroma`.
            3. **Retrieve** — Your question is embedded; optional **BM25 + RRF** merges keyword and semantic hits.
            4. **Answer** — **Ollama** (or Gemini if configured) answers **only from retrieved context**.
            """
        )
        if st.button("Clear chat history"):
            st.session_state.chat_messages = []
            st.session_state.display_messages = []
            st.rerun()


main()
