"""Tests for AudioAgent (5 separate results, explicit mock only), KnowledgeRAGAgent, bilingual ReasoningLLMAgent, and 3-agent LangGraph."""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest

os.environ.setdefault("RAG_FORCE_HASH_EMBEDDINGS", "true")
os.environ.setdefault("QDRANT_IN_MEMORY", "true")

from agents.audio_agent.agent import AudioAgent
from agents.configs.settings import AgentConfig
from agents.graph.cardio_graph import build_cardio_graph
from agents.graph.workflow import run_cardio_workflow
from agents.knowledge_rag_agent.agent import KnowledgeRAGAgent
from agents.prompts.templates import detect_language
from agents.reasoning_llm_agent.agent import ReasoningLLMAgent
from agents.schemas.models import AudioAnalysisResult, RAGContextResult
from rag_engine.configs.settings import DEFAULT_GUIDELINES_DIR
from rag_engine.pipeline.rag_pipeline import RAGPipeline
from rag_engine.vector_store.qdrant_store import QdrantStore


def test_audio_agent_explicit_mock_mode_is_labelled_simulated(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MOCK_AUDIO", "true")
    agent = AudioAgent(config=AgentConfig(mock_audio=True))
    update = agent.run({"filename": "sample.wav"})

    parsed = AudioAnalysisResult.model_validate(update["audio_result"])
    assert parsed.simulated is True and parsed.status == "ok"
    assert all(m.model_name.startswith("Simulated") for m in parsed.models)


def test_audio_agent_engine_offline_is_unavailable_not_mock(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MOCK_AUDIO", "false")

    def fake_post(*args, **kwargs):
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr("agents.audio_agent.agent.post_audio_to_engine", fake_post)
    agent = AudioAgent(config=AgentConfig(audio_engine_url="http://127.0.0.1:59999", mock_audio=False))
    update = agent.run({"filename": "heart.wav", "wav_bytes": b"RIFFfakewav"})

    parsed = AudioAnalysisResult.model_validate(update["audio_result"])
    assert parsed.status == "unavailable" and parsed.simulated is False
    assert parsed.models == []
    assert "audio analysis unavailable" in parsed.unavailable_reason
    assert update["errors"]


def test_detect_language_english_and_french():
    assert detect_language("systolic murmur aortic stenosis echocardiography") == "en"
    assert detect_language("souffle cardiaque rétrécissement aortique ETT") == "fr"


def test_knowledge_rag_agent_retrieves_guidelines(tmp_path: Path):
    store = QdrantStore(host=":memory:", collection_name="agent_rag_test")
    rag = RAGPipeline(guidelines_dir=tmp_path, store=store)
    agent = KnowledgeRAGAgent(rag_pipeline=rag)
    update = agent.run({"audio_result": {"status": "ok", "models": []},
                        "patient_context": "65yo patient with harsh systolic murmur"})
    rag_ctx = RAGContextResult.model_validate(update["rag_context"])
    assert len(rag_ctx.retrieved_chunks) >= 1
    assert any("systolic" in chunk.content.lower() or "aortic" in chunk.content.lower() for chunk in rag_ctx.retrieved_chunks)


FIVE_MODELS = [
    {"model_key": "svm_linear", "model_name": "SVM (linear)", "prediction_label": "Abnormal", "score": 0.4, "threshold": 0.0},
    {"model_key": "svm_rbf", "model_name": "SVM (RBF)", "prediction_label": "Normal", "score": -0.6, "threshold": 0.0,
     "selected_by_benchmark": True},
    {"model_key": "decision_tree", "model_name": "Decision Tree", "prediction_label": "Abnormal", "score": 0.7, "threshold": 0.3},
    {"model_key": "cnn_custom", "model_name": "CNN", "prediction_label": "Normal", "score": 0.2, "threshold": 0.29},
    {"model_key": "vgg16_transfer", "model_name": "VGG16", "prediction_label": "Normal", "score": 0.3, "threshold": 0.5},
]


def test_reasoning_agent_mock_llm_is_labelled_no_llm_and_only_lists_results_and_passages(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MOCK_LLM", "true")
    agent = ReasoningLLMAgent(config=AgentConfig(mock_llm=True))
    update = agent.run(
        {
            "audio_result": {"status": "ok", "models": FIVE_MODELS},
            "rag_context": {
                "query": "systolic murmur ESC guidelines",
                "retrieved_chunks": [{"source": "ESC_2021_VHD_Guidelines_Auscultation.md", "section": "Systolic Murmurs",
                                      "score": 0.88, "content": "Transthoracic echocardiography (TTE) is first-line imaging."}],
                "summary": "ESC systolic murmur guidelines",
            },
            "patient_context": "systolic murmur aortic stenosis echocardiography",
        }
    )
    report = update["reasoning_report"]
    assert report["report_status"] == "no_llm" and report["llm_used"] is False
    assert report["summary"].startswith("No LLM used.")
    for m in FIVE_MODELS:
        assert f"{m['model_name']}: {m['prediction_label']}" in report["summary"]
    assert report["guideline_references"] == ["[1] ESC_2021_VHD_Guidelines_Auscultation.md"]
    assert report["recommended_next_steps"] == []
    assert report["disclaimer"]


def test_cardio_graph_compiles_with_three_nodes():
    compiled = build_cardio_graph().compile()
    assert set(["audio_agent", "knowledge_rag_agent", "reasoning_llm_agent"]).issubset(compiled.nodes.keys())


def test_full_three_agent_langgraph_workflow_bilingual_with_real_pdfs(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MOCK_AUDIO", "true")
    monkeypatch.setenv("MOCK_LLM", "true")
    store = QdrantStore(host=":memory:", collection_name="full_graph_real_pdfs_test")
    rag = RAGPipeline(guidelines_dir=DEFAULT_GUIDELINES_DIR, store=store)

    en_state = run_cardio_workflow(
        {"filename": "test_pcg.wav", "patient_context": "systolic murmur aortic stenosis echocardiography", "mock_audio": True},
        config=AgentConfig(mock_audio=True, mock_llm=True),
        rag_pipeline=rag,
    )
    assert en_state["audio_result"]["simulated"] is True
    assert len(en_state["rag_context"]["retrieved_chunks"]) >= 1
    assert en_state["reasoning_report"]["report_status"] == "no_llm"

    fr_state = run_cardio_workflow(
        {"filename": "test_pcg_fr.wav", "patient_context": "souffle cardiaque rétrécissement aortique ETT", "mock_audio": True},
        config=AgentConfig(mock_audio=True, mock_llm=True),
        rag_pipeline=rag,
    )
    assert len(fr_state["rag_context"]["retrieved_chunks"]) >= 1
    assert fr_state["reasoning_report"]["summary"].startswith("Aucun LLM utilisé.")
    assert [step["node"] for step in fr_state["trace"]] == ["audio_agent", "knowledge_rag_agent", "reasoning_llm_agent"]
