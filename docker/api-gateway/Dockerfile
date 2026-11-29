# ──────────────────────────────────────────────
# Service 5: api-gateway (thin FastAPI proxy, no ML libraries)
#   /analyze_pcg -> audio-engine, /explain -> agent-orchestrator, /health -> both
# ──────────────────────────────────────────────
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY api_gateway/requirements.txt ./requirements.txt
RUN pip install --timeout 120 --retries 10 -r requirements.txt

COPY api_gateway ./api_gateway
RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8080
HEALTHCHECK --interval=20s --timeout=10s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=5)" || exit 1

CMD ["uvicorn", "api_gateway.main:app", "--host", "0.0.0.0", "--port", "8080"]
