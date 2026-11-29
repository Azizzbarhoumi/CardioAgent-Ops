"""api-gateway (Service 5): single public entry point for the `agents` profile.

It does no ML work itself. It forwards:
  POST /analyze_pcg  -> audio-engine  /analyze_pcg   (same response as the analysis API)
  POST /explain      -> agent-orchestrator /run_pipeline (audio + RAG + LLM report)
  GET  /health       -> its own status plus both upstreams

The React frontend does NOT go through this gateway; it keeps calling the
analysis API (audio-engine) directly.
"""

from __future__ import annotations

import os
from typing import Any

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

AUDIO_ENGINE_URL = os.getenv("AUDIO_ENGINE_URL", "http://audio-engine:8000").rstrip("/")
ORCHESTRATOR_URL = os.getenv("ORCHESTRATOR_URL", "http://agent-orchestrator:8001").rstrip("/")
ANALYZE_TIMEOUT_S = float(os.getenv("GATEWAY_ANALYZE_TIMEOUT_S", "120"))
EXPLAIN_TIMEOUT_S = float(os.getenv("GATEWAY_EXPLAIN_TIMEOUT_S", "600"))

app = FastAPI(title="CardioAgent-Ops API Gateway", version="1.0.0")


async def _probe(url: str) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{url}/health")
        return {"ok": r.status_code == 200, "status_code": r.status_code}
    except httpx.HTTPError as exc:
        return {"ok": False, "error": type(exc).__name__}


@app.get("/health")
async def health() -> JSONResponse:
    upstreams = {
        "audio-engine": await _probe(AUDIO_ENGINE_URL),
        "agent-orchestrator": await _probe(ORCHESTRATOR_URL),
    }
    ok = all(u["ok"] for u in upstreams.values())
    return JSONResponse(
        status_code=200 if ok else 503,
        content={"status": "ok" if ok else "degraded", "service": "api-gateway", "upstreams": upstreams},
    )


async def _forward(url: str, file: UploadFile, data: dict[str, str], timeout: float) -> JSONResponse:
    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Empty file.")
    files = {"file": (file.filename or "recording.wav", payload, file.content_type or "audio/wav")}
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.post(url, files=files, data=data)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Upstream unreachable: {type(exc).__name__}") from exc
    try:
        body = r.json()
    except ValueError:
        body = {"detail": r.text[:2000]}
    return JSONResponse(status_code=r.status_code, content=body)


@app.post("/analyze_pcg")
async def analyze_pcg(file: UploadFile = File(...)) -> JSONResponse:
    return await _forward(f"{AUDIO_ENGINE_URL}/analyze_pcg", file, {}, ANALYZE_TIMEOUT_S)


@app.post("/explain")
async def explain(
    file: UploadFile = File(...),
    user_prompt: str = Form(default="Analyse this heart sound recording."),
) -> JSONResponse:
    return await _forward(
        f"{ORCHESTRATOR_URL}/run_pipeline", file, {"user_prompt": user_prompt}, EXPLAIN_TIMEOUT_S
    )
