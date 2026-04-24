# Enterprise Document RAG Assistant

End-to-end **Retrieval-Augmented Generation** over PDFs: ingest → chunk → **HuggingFace embeddings** → **ChromaDB** → hybrid retrieval (vector + **BM25** via **RRF**) → **Google Gemini** answers grounded in retrieved context.

## Features

| Area | What you get |
|------|----------------|
| Ingestion | PDF upload, text extraction (`pypdf`), recursive splitting (`langchain-text-splitters`) |
| Embeddings | Local `sentence-transformers` (default: `all-MiniLM-L6-v2`) |
| Vector store | Persistent **ChromaDB** under `RAG_DATA_DIR` |
| Retrieval | Dense search + optional **keyword (BM25)** merged with **Reciprocal Rank Fusion** |
| Generation | Strict context-only system prompt; **source references** (file + page + excerpt) |
| UI | **Streamlit** chat with **memory**, optional metrics |
| API | **FastAPI** `/ingest`, `/ask`, `/stats`, `/health` |
| Evaluation | Heuristic retrieval overlap + answer↔context token overlap (debugging, not formal benchmarks) |
| Deploy | **Dockerfile** (Streamlit default; override CMD for Uvicorn) |

## Project layout

```
doc_rag/
  config.py           # Environment-driven settings
  app_state.py        # Shared services (cached embedder / store)
  ingestion/         # PDF load + chunking
  embeddings/        # HuggingFace embedder
  vectorstore/       # Chroma wrapper
  retrieval/         # Hybrid RRF retriever
  generation/        # LLM client + RAG prompt
  evaluation/        # Lightweight metrics
streamlit_app.py      # Interactive UI
api/main.py           # REST API
```

## Quick start

### 1. Python environment

Use **Python 3.11 or 3.12** if possible (PyTorch / `sentence-transformers` wheels are most reliable there). Ensure enough free disk space for dependencies (several GB including model download).

```bash
cd RAG
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
```

### 2. Configuration

Copy `.env.example` to `.env` and set at least:

- `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) — required for answers; create a key in [Google AI Studio](https://aistudio.google.com/apikey).
- `LLM_MODEL` — e.g. `gemini-2.0-flash`, `gemini-1.5-flash`, `gemini-1.5-pro`.

### 3. Run Streamlit

```bash
streamlit run streamlit_app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`). Upload PDFs from the sidebar, then ask questions.

### 4. Run FastAPI (optional)

From the **project root** (folder containing `doc_rag` and `api`):

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

- `POST /ingest` — multipart form, field name `files`, one or more PDFs.
- `POST /ask` — JSON body: `question`, optional `use_hybrid`, optional `history` (list of `{role, content}`).

Example:

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d "{\"question\":\"What is the refund policy?\",\"use_hybrid\":true}"
```

## Docker

Build and run Streamlit (default):

```bash
docker build -t doc-rag .
docker run --rm -p 8501:8501 --env-file .env -v rag-data:/app/data doc-rag
```

Run **FastAPI** instead:

```bash
docker run --rm -p 8000:8000 --env-file .env -v rag-data:/app/data doc-rag \
  uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Mount `/app/data` so Chroma indices survive container restarts.

## Cloud deployment notes

- **Streamlit Community Cloud**: set secrets for `GEMINI_API_KEY` or `GOOGLE_API_KEY` (and optional vars). Main file: `streamlit_app.py`. Ensure persistent storage if you need the index across sessions (Community Cloud is ephemeral unless you use linked storage).
- **Hugging Face Spaces**: use a Docker SDK Space with this `Dockerfile`, or a Streamlit Space pointing at `streamlit_app.py`; provide secrets for the Gemini API key.
- **Production**: put the app behind HTTPS, restrict API keys, and consider a managed vector DB if you scale beyond single-node Chroma.

## Design choices (hallucination control)

- System prompt instructs the model to answer **only** from `CONTEXT` and to refuse when information is missing.
- Retrieved chunks are labeled with **source file and page** in the prompt and returned to the UI/API as **citations**.
- Low temperature by default (`LLM_TEMPERATURE=0.1`).
- Answers use the **`google-genai`** Python SDK (not the deprecated `google-generativeai` package).

## License

Use and modify freely for internal or commercial projects; add your own license file if you redistribute.
