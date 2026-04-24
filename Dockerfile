# Enterprise document RAG — Streamlit UI (default) or FastAPI via command override.
FROM python:3.11-slim-bookworm

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Warm embedding model to avoid first-request download latency (optional; increases image size)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY doc_rag ./doc_rag
COPY streamlit_app.py .
COPY api ./api

ENV RAG_DATA_DIR=/app/data
ENV PYTHONUNBUFFERED=1

RUN mkdir -p /app/data/chroma

EXPOSE 8501 8000

# Streamlit Cloud / Hugging Face Spaces style: bind all interfaces
CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
