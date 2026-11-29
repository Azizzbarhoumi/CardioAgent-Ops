"""The agent report is built on the ONNX best model, and the graph keeps what the LLM prompt needs."""
from __future__ import annotations

import pytest

from agents.audio_agent.agent import AudioAgent, map_onnx_response
from agents.configs.settings import AgentConfig
from agents.prompts.templates import build_reasoning_prompt
from agents.schemas.models import AudioAnalysisResult, RAGContextResult, RAGGuidelineChunk
from agents.state.agent_state import AgentState

FIVE = {"filename": "a.wav", "results": [
    {"model_key": "svm_linear", "model_name": "SVM (linear)", "prediction": 1, "prediction_label": "Abnormal", "score": 0.4, "threshold": 0.0},
    {"model_key": "svm_rbf", "model_name": "SVM (RBF)", "prediction": 0, "prediction_label": "Normal", "score": -0.6, "threshold": 0.0},
    {"model_key": "decision_tree", "model_name": "Decision Tree", "prediction": 1, "prediction_label": "Abnormal", "score": 0.7, "threshold": 0.3},
    {"model_key": "cnn_custom", "model_name": "CNN", "prediction": 0, "prediction_label": "Normal", "score": 0.2, "threshold": 0.29},
    {"model_key": "vgg16_transfer", "model_name": "VGG16", "prediction": 0, "prediction_label": "Normal", "score": 0.3, "threshold": 0.5},
]}
ONNX = {"model_key": "svm_rbf", "model_name": "SVM (RBF)", "runtime": "onnxruntime", "score": -0.6, "threshold": 0.0,
        "label_rule": "decision_score > 0", "prediction": 0, "prediction_label": "Normal",
        "cv_test_metrics": {"recall": 0.839, "balanced_accuracy": 0.812}}


def test_best_model_decides_not_the_first_abnormal_vote():
    from agents.audio_agent.agent import summarize_models
    r = map_onnx_response(ONNX, summarize_models(FIVE))
    assert r.prediction == "normal"  # 2 of 5 say abnormal, but the best model says normal
    assert r.model_used == "SVM (RBF) (ONNX)"
    assert r.raw_details["abnormal_votes"] == 2 and r.raw_details["models_evaluated"] == 5


def test_audio_agent_calls_both_endpoints(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MOCK_AUDIO", "false")
    monkeypatch.setattr("agents.audio_agent.agent.post_audio_to_engine", lambda **_: FIVE)
    monkeypatch.setattr("agents.audio_agent.agent.post_audio_to_onnx", lambda **_: ONNX)
    out = AudioAgent(config=AgentConfig(mock_audio=False)).run({"filename": "a.wav", "wav_bytes": b"RIFF"})
    assert out["audio_prediction_label"] == "Normal"
    assert out["best_model"]["runtime"] == "onnxruntime" and len(out["all_models"]) == 5
    assert AudioAnalysisResult.model_validate(out["audio_result"]).source == "audio-engine"
    assert out["errors"] == []


def test_audio_agent_falls_back_to_vote_when_onnx_missing(monkeypatch: pytest.MonkeyPatch):
    import httpx

    def boom(**_):
        raise httpx.ConnectError("no onnx")

    monkeypatch.setenv("MOCK_AUDIO", "false")
    monkeypatch.setattr("agents.audio_agent.agent.post_audio_to_engine", lambda **_: FIVE)
    monkeypatch.setattr("agents.audio_agent.agent.post_audio_to_onnx", boom)
    out = AudioAgent(config=AgentConfig(mock_audio=False)).run({"filename": "a.wav", "wav_bytes": b"RIFF"})
    assert any(e.startswith("onnx_best_model_unavailable") for e in out["errors"])
    assert out["audio_result"]["source"] == "audio-engine"


def test_prompt_contains_best_model_and_guideline_excerpts():
    from agents.audio_agent.agent import summarize_models
    audio = map_onnx_response(ONNX, summarize_models(FIVE))
    rag = RAGContextResult(query="q", retrieved_chunks=[RAGGuidelineChunk(source="ESC 2025.pdf", score=0.65, content="TTE is recommended")])
    prompt = build_reasoning_prompt(audio, rag, "What do the ESC guidelines say?")
    assert "ONNX Runtime" in prompt and "balanced_accuracy=0.812" in prompt and "2/5" in prompt
    assert "TTE is recommended" in prompt


def test_graph_state_keeps_keys_the_next_agents_read():
    keys = AgentState.__annotations__
    for k in ("audio_result", "best_model", "all_models", "rag_context_obj", "reasoning_report"):
        assert k in keys, k  # LangGraph drops undeclared keys between nodes
