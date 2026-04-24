"""
FastAPI REST API for the same RAG pipeline (upload + ask + optional chat history).

Run: uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from doc_rag.app_state import (
    get_rag_pipeline,
    get_retriever,
    get_settings,
    get_store,
    ingest_pdf_bytes,
)
from doc_rag.evaluation.metrics import answer_uses_context_heuristic, score_retrieval_quality
from doc_rag.generation.llm_client import ChatMessage

app = FastAPI(title="Document RAG API", version="1.0.0")


class ChatTurn(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str


class AskRequest(BaseModel):
    question: str
    use_hybrid: bool = True
    history: list[ChatTurn] = Field(default_factory=list)


class SourceOut(BaseModel):
    source_file: str
    page_number: int
    excerpt: str


class MetricsOut(BaseModel):
    num_chunks: int
    query_token_overlap_mean: float
    context_chars: int
    answer_context_token_overlap: float | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceOut]
    metrics: MetricsOut


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/stats")
def stats() -> dict[str, int]:
    store = get_store()
    return {"chunk_count": store.count()}


@app.post("/ingest")
async def ingest(files: list[UploadFile] = File(...)) -> dict[str, object]:
    if not files:
        raise HTTPException(400, "No files uploaded")
    settings = get_settings()
    total_chunks = 0
    names: list[str] = []
    for uf in files:
        if not uf.filename or not uf.filename.lower().endswith(".pdf"):
            raise HTTPException(400, f"Not a PDF: {uf.filename}")
        raw = await uf.read()
        _, n = ingest_pdf_bytes(raw, uf.filename, settings)
        total_chunks += n
        names.append(uf.filename)
    return {"ingested_files": names, "chunks_added": total_chunks, "total_chunks": get_store().count()}


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest) -> AskResponse:
    settings = get_settings()
    retriever = get_retriever(settings)
    retrieved = retriever.retrieve(body.question, use_hybrid=body.use_hybrid)
    report = score_retrieval_quality(body.question, retrieved)

    if not retrieved:
        return AskResponse(
            answer="No documents in the index. POST /ingest with PDFs first.",
            sources=[],
            metrics=MetricsOut(
                num_chunks=0,
                query_token_overlap_mean=report.query_token_overlap_mean,
                context_chars=0,
                answer_context_token_overlap=None,
            ),
        )

    if not settings.llm_is_ready():
        raise HTTPException(
            503,
            "LLM not configured: for Ollama set LLM_PROVIDER=ollama and LLM_MODEL; "
            "for Gemini set LLM_PROVIDER=gemini and GEMINI_API_KEY",
        )

    history = [ChatMessage(role=t.role, content=t.content) for t in body.history]
    pipeline = get_rag_pipeline(settings)
    result = pipeline.answer(body.question, retrieved, chat_history=history)
    overlap = answer_uses_context_heuristic(result.answer, retrieved)

    return AskResponse(
        answer=result.answer,
        sources=[
            SourceOut(
                source_file=s.source_file,
                page_number=s.page_number,
                excerpt=s.excerpt,
            )
            for s in result.sources
        ],
        metrics=MetricsOut(
            num_chunks=report.num_chunks,
            query_token_overlap_mean=report.query_token_overlap_mean,
            context_chars=report.context_chars,
            answer_context_token_overlap=overlap,
        ),
    )
