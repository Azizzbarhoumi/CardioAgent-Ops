# ──────────────────────────────────────────────
# Service 4: agent-orchestrator (LangGraph: Audio -> Knowledge RAG -> Reasoning LLM)
# Only this image carries PyTorch (CPU wheels, for sentence-transformers embeddings).
# The audio-engine image stays TensorFlow-only.
# ──────────────────────────────────────────────
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface

WORKDIR /app

# CPU-only torch first, so sentence-transformers does not pull the CUDA build (~4 GB).
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY agents/requirements.txt ./requirements-agents.txt
COPY rag_engine/requirements.txt ./requirements-rag.txt
RUN pip install --timeout 120 --retries 10 -r requirements-agents.txt -r requirements-rag.txt python-multipart

COPY agents ./agents
COPY rag_engine ./rag_engine
COPY shared ./shared

RUN useradd --create-home --uid 10001 app && mkdir -p /cache/huggingface && chown -R app /cache
USER app

EXPOSE 8001
HEALTHCHECK --interval=20s --timeout=10s --start-period=60s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/health', timeout=5)" || exit 1

CMD ["uvicorn", "agents.orchestrator.server:app", "--host", "0.0.0.0", "--port", "8001"]
