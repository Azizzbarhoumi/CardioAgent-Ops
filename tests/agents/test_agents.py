"""Tests for AudioAgent mock mode, KnowledgeRAGAgent, bilingual ReasoningLLMAgent, and 3-agent LangGraph."""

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
from agents.schemas.models import AudioAnalysisResult, ClinicalReasoningReport, RAGContextResult
from rag_engine.configs.settings import DEFAULT_GUIDELINES_DIR
from rag_engine.pipeline.rag_pipeline import RAGPipeline
from rag_engine.vector_store.qdrant_store import QdrantStore


def test_audio_agent_explicit_mock_mode(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MOCK_AUDIO", "true")
    agent = AudioAgent(config=AgentConfig(mock_audio=True))
    update = agent.run({"filename": "sample.wav"})

    parsed = AudioAnalysisResult.model_validate(update["audio_result"])
    assert parsed.prediction == "abnormal"
    assert parsed.confidence == pytest.approx(0.91)
    assert parsed.suspected_timing == "systolic"
    assert parsed.source == "mock"


def test_audio_agent_automatic_fallback_when_engine_offline(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MOCK_AUDIO", "false")

    def fake_post(*args, **kwargs):
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr("agents.audio_agent.agent.post_audio_to_engine", fake_post)
    agent = AudioAgent(config=AgentConfig(audio_engine_url="http://127.0.0.1:59999", mock_audio=False))
    update = agent.run({"filename": "heart.wav", "wav_bytes": b"RIFFfakewav"})

    parsed = AudioAnalysisResult.model_validate(update["audio_result"])
    assert parsed.prediction == "abnormal"
    assert parsed.confidence == pytest.approx(0.91)
    assert parsed.suspected_timing == "systolic"
    assert parsed.source == "mock"
    assert update["errors"]


def test_detect_language_english_and_french():
    assert detect_language("systolic murmur aortic stenosis echocardiography") == "en"
    assert detect_language("souffle cardiaque rétrécissement aortique ETT") == "fr"


def test_knowledge_rag_agent_retrieves_guidelines(tmp_path: Path):
    store = QdrantStore(host=":memory:", collection_name="agent_rag_test")
    rag = RAGPipeline(guidelines_dir=tmp_path, store=store)
    agent = KnowledgeRAGAgent(rag_pipeline=rag)
    update = agent.run(
        {
            "audio_result": {
                "prediction": "abnormal",
                "confidence": 0.91,
                "suspected_timing": "systolic",
                "model_used": "mock_pcg_ensemble",
                "source": "mock",
            },
            "patient_context": "65yo patient with harsh systolic murmur",
        }
    )
    rag_ctx = RAGContextResult.model_validate(update["rag_context"])
    assert len(rag_ctx.retrieved_chunks) >= 1
    assert any("systolic" in chunk.content.lower() or "aortic" in chunk.content.lower() for chunk in rag_ctx.retrieved_chunks)


def test_reasoning_llm_agent_schema_validation_offline(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MOCK_LLM", "true")
    agent = ReasoningLLMAgent(config=AgentConfig(mock_llm=True))
    update = agent.run(
        {
            "audio_result": {
                "prediction": "abnormal",
                "confidence": 0.91,
                "suspected_timing": "systolic",
                "model_used": "mock_pcg_ensemble",
                "source": "mock",
            },
            "rag_context": {
                "query": "systolic murmur ESC guidelines",
                "retrieved_chunks": [
                    {
                        "source": "ESC_2021_VHD_Guidelines_Auscultation.md",
                        "section": "Systolic Murmurs",
                        "score": 0.88,
                        "content": "Transthoracic echocardiography (TTE) is first-line imaging.",
                    }
                ],
                "summary": "ESC systolic murmur guidelines",
            },
            "patient_context": "systolic murmur aortic stenosis echocardiography",
        }
    )
    report = ClinicalReasoningReport.model_validate(update["reasoning_report"])
    assert report.risk_level == "high"
    assert report.grounded is True
    assert "ESC_2021_VHD_Guidelines_Auscultation.md" in report.guideline_references
    assert len(report.recommended_next_steps) >= 1


def test_cardio_graph_compiles_with_three_nodes():
    compiled = build_cardio_graph().compile()
    assert set(["audio_agent", "knowledge_rag_agent", "reasoning_llm_agent"]).issubset(compiled.nodes.keys())


def test_full_three_agent_langgraph_workflow_bilingual_with_real_pdfs(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MOCK_AUDIO", "true")
    monkeypatch.setenv("MOCK_LLM", "true")
    store = QdrantStore(host=":memory:", collection_name="full_graph_real_pdfs_test")
    rag = RAGPipeline(guidelines_dir=DEFAULT_GUIDELINES_DIR, store=store)

    # 1. English prompt against real PDFs
    en_state = run_cardio_workflow(
        {
            "filename": "test_pcg.wav",
            "patient_context": "systolic murmur aortic stenosis echocardiography",
            "mock_audio": True,
        },
        config=AgentConfig(mock_audio=True, mock_llm=True),
        rag_pipeline=rag,
    )
    assert en_state["audio_result"]["prediction"] == "abnormal"
    assert en_state["audio_result"]["confidence"] == pytest.approx(0.91)
    assert len(en_state["rag_context"]["retrieved_chunks"]) >= 1
    en_report = ClinicalReasoningReport.model_validate(en_state["reasoning_report"])
    assert en_report.risk_level == "high"
    assert "echocardiography" in en_report.summary.lower() or "tte" in en_report.recommended_next_steps[0].lower()

    # 2. French prompt against real PDFs
    fr_state = run_cardio_workflow(
        {
            "filename": "test_pcg_fr.wav",
            "patient_context": "souffle cardiaque rétrécissement aortique ETT",
            "mock_audio": True,
        },
        config=AgentConfig(mock_audio=True, mock_llm=True),
        rag_pipeline=rag,
    )
    assert len(fr_state["rag_context"]["retrieved_chunks"]) >= 1
    fr_report = ClinicalReasoningReport.model_validate(fr_state["reasoning_report"])
    assert fr_report.risk_level == "high"
    assert "échocardiographie" in fr_report.summary.lower() or "ett" in fr_report.summary.lower()
    assert any("rétrécissement aortique" in cond.lower() for cond in fr_report.suspected_conditions)
    assert [step["node"] for step in fr_state["trace"]] == [
        "audio_agent",
        "knowledge_rag_agent",
        "reasoning_llm_agent",
    ]
