"""api-gateway: health aggregation and upstream failure handling (no network needed)."""

from __future__ import annotations

import importlib

from fastapi.testclient import TestClient


def _client(monkeypatch):
    monkeypatch.setenv("AUDIO_ENGINE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("ORCHESTRATOR_URL", "http://127.0.0.1:9")
    import api_gateway.main as gw

    return TestClient(importlib.reload(gw).app)


def test_health_reports_degraded_when_upstreams_down(monkeypatch):
    r = _client(monkeypatch).get("/health")
    assert r.status_code == 503
    body = r.json()
    assert body["status"] == "degraded"
    assert set(body["upstreams"]) == {"audio-engine", "agent-orchestrator"}
    assert not any(u["ok"] for u in body["upstreams"].values())


def test_analyze_pcg_returns_502_when_audio_engine_unreachable(monkeypatch):
    r = _client(monkeypatch).post("/analyze_pcg", files={"file": ("a.wav", b"RIFF0000", "audio/wav")})
    assert r.status_code == 502


def test_empty_upload_rejected(monkeypatch):
    r = _client(monkeypatch).post("/explain", files={"file": ("a.wav", b"", "audio/wav")})
    assert r.status_code == 400
