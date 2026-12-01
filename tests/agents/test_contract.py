"""Audio-agent / report contract: one test per rule.

1. the five model results stay separate, values unchanged, no combined label
2. no "first abnormal wins" vote and no derived confidence anywhere
3. the benchmark-selected model is only marked, never the verdict
4. no hard-coded timing ("systolic")
5. mock only when set explicitly, always labelled simulated; failures give "unavailable" states
6. LLM failure -> "report unavailable", never a template report
7. guardrails: no combined diagnosis, no contradiction, citations only from passages, no doses, disclaimer
"""
from __future__ import annotations

import inspect
import json

import httpx
import pytest

import agents.audio_agent.agent as audio_mod
import agents.reasoning_llm_agent.agent as reasoning_mod
from agents.audio_agent.agent import AudioAgent, models_from_engine
from agents.configs.settings import AgentConfig
from agents.prompts.templates import build_rag_query, build_reasoning_prompt
from agents.reasoning_llm_agent.agent import ReasoningLLMAgent
from agents.schemas.models import AudioAnalysisResult, LLMExplanation, RAGContextResult, RAGGuidelineChunk
from agents.shared.report_guardrails import check_explanation

ENGINE = {"filename": "a.wav", "duration_s": 18.4, "results": [
    {"model_key": "svm_linear", "model_name": "SVM (linear)", "prediction": 1, "prediction_label": "Abnormal",
     "score": 0.4123, "score_type": "decision_score", "threshold": 0.0, "label_rule": "decision_score > 0"},
    {"model_key": "svm_rbf", "model_name": "SVM (RBF)", "prediction": 0, "prediction_label": "Normal",
     "score": -0.6001, "score_type": "decision_score", "threshold": 0.0, "label_rule": "decision_score > 0"},
    {"model_key": "decision_tree", "model_name": "Decision Tree", "prediction": 1, "prediction_label": "Abnormal",
     "score": 0.7, "score_type": "probability", "threshold": 0.2982, "label_rule": "P(abnormal) >= threshold"},
    {"model_key": "cnn_custom", "model_name": "CNN", "prediction": 0, "prediction_label": "Normal",
     "score": 0.21, "score_type": "probability", "threshold": 0.2874, "label_rule": "P(abnormal) >= threshold"},
    {"model_key": "vgg16_transfer", "model_name": "VGG16", "prediction": 0, "prediction_label": "Normal",
     "score": 0.3, "score_type": "probability", "threshold": 0.4965, "label_rule": "P(abnormal) >= threshold"},
]}
RAG = RAGContextResult(query="q", retrieved_chunks=[
    RAGGuidelineChunk(source="ESC 2025.pdf", score=0.65, content="Echocardiography is the key diagnostic tool."),
    RAGGuidelineChunk(source="Auscultation.pdf", score=0.6, content="Systolic murmurs may be innocent."),
])


def _run_audio(monkeypatch, meta=None, meta_error=None):
    monkeypatch.setenv("MOCK_AUDIO", "false")
    monkeypatch.setattr(audio_mod, "post_audio_to_engine", lambda **_: ENGINE)

    def get_meta(**_):
        if meta_error:
            raise meta_error
        return meta or {"model_key": "svm_rbf", "selection": "highest mean test recall"}

    monkeypatch.setattr(audio_mod, "get_onnx_model_meta", get_meta)
    return AudioAgent(config=AgentConfig(mock_audio=False)).run({"filename": "a.wav", "wav_bytes": b"RIFF"})


def _audio(monkeypatch) -> AudioAnalysisResult:
    return AudioAnalysisResult.model_validate(_run_audio(monkeypatch)["audio_result"])


# 1 ---------------------------------------------------------------------------------------------------------
def test_five_results_separate_and_unchanged(monkeypatch):
    out = _run_audio(monkeypatch)
    a = AudioAnalysisResult.model_validate(out["audio_result"])
    assert a.status == "ok" and a.simulated is False and len(a.models) == 5
    for got, src in zip(a.models, ENGINE["results"]):
        assert (got.model_key, got.prediction_label, got.score, got.threshold, got.score_type, got.label_rule) == (
            src["model_key"], src["prediction_label"], src["score"], src["threshold"], src["score_type"], src["label_rule"])
    for key in ("audio_prediction_label", "audio_confidence", "audio_model_name", "best_model"):
        assert key not in out
    assert not {"prediction", "confidence", "prediction_label"} & set(out["audio_result"])


# 2 ---------------------------------------------------------------------------------------------------------
def test_no_vote_and_no_derived_confidence_in_code():
    src = inspect.getsource(audio_mod) + inspect.getsource(reasoning_mod)
    for forbidden in ("abnormal_votes", "math.exp", "_normalize_confidence", "_map_engine_response", "confidence="):
        assert forbidden not in src, forbidden


# 3 ---------------------------------------------------------------------------------------------------------
def test_selected_model_is_marked_not_the_verdict(monkeypatch):
    a = _audio(monkeypatch)
    assert [m.model_key for m in a.models if m.selected_by_benchmark] == ["svm_rbf"]
    assert a.selected_model_key == "svm_rbf"
    prompt = build_reasoning_prompt(a, RAG, "What does it mean?")
    assert "SVM (RBF): Normal" in prompt and "[selected by the benchmark, not a verdict]" in prompt
    for m in ENGINE["results"]:
        assert f"{m['model_name']}: {m['prediction_label']}" in prompt


def test_unknown_selection_does_not_mark_any_model(monkeypatch):
    out = _run_audio(monkeypatch, meta_error=httpx.ConnectError("no onnx"))
    a = AudioAnalysisResult.model_validate(out["audio_result"])
    assert a.status == "ok" and len(a.models) == 5 and not any(m.selected_by_benchmark for m in a.models)
    assert any(e.startswith("benchmark_selection_unknown") for e in out["errors"])


# 4 ---------------------------------------------------------------------------------------------------------
def test_no_hard_coded_timing(monkeypatch):
    assert "systolic" not in inspect.getsource(audio_mod).lower()
    assert "suspected_timing" not in AudioAnalysisResult.model_fields
    assert build_rag_query("") .startswith("heart sound")  # no label folded into the retrieval query
    assert "abnormal" not in build_rag_query("What does it mean?").lower()


# 5 ---------------------------------------------------------------------------------------------------------
def test_no_wav_is_unavailable(monkeypatch):
    monkeypatch.setenv("MOCK_AUDIO", "false")
    out = AudioAgent(config=AgentConfig(mock_audio=False)).run({"filename": "a.wav"})
    a = AudioAnalysisResult.model_validate(out["audio_result"])
    assert a.status == "unavailable" and a.models == [] and not a.simulated
    assert "audio analysis unavailable" in a.unavailable_reason


def test_mock_only_when_explicit_and_labelled(monkeypatch):
    monkeypatch.setenv("MOCK_AUDIO", "true")
    a = AudioAnalysisResult.model_validate(AudioAgent(config=AgentConfig(mock_audio=True)).run({"filename": "a.wav"})["audio_result"])
    assert a.simulated is True and "simulated" in (a.selection_rule or "")


def test_api_output_carries_simulated_banner(monkeypatch):
    from fastapi.testclient import TestClient

    import agents.orchestrator.server as server

    async def fake(wav, filename, prompt):
        return {"audio_result": {"status": "ok", "simulated": True, "models": [m.model_dump() for m in audio_mod.SIMULATED_MODELS]},
                "rag_sources": [], "rag_context": "",
                "reasoning_report": {"report_status": "no_llm", "llm_used": False, "summary": "No LLM used.",
                                     "disclaimer": "Educational project only."}, "errors": []}

    monkeypatch.setattr(server, "run_pipeline", fake)
    body = TestClient(server.app).post("/run_pipeline", files={"file": ("a.wav", b"RIFF", "audio/wav")}).json()
    assert body["simulated"] is True and body["banner"] == "Simulated, not a real analysis."


# 6 ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("failure", [httpx.ConnectError("down"), httpx.ReadTimeout("slow"), "not json", '{"foo": 1}'])
def test_llm_failure_gives_report_unavailable(monkeypatch, failure):
    monkeypatch.setenv("MOCK_LLM", "false")

    def fake_chat(**_):
        if isinstance(failure, Exception):
            raise failure
        return failure

    monkeypatch.setattr(reasoning_mod, "call_ollama_chat", fake_chat)
    out = ReasoningLLMAgent(config=AgentConfig(mock_llm=False)).run(
        {"audio_result": _audio(monkeypatch).model_dump(), "rag_context": RAG.model_dump(), "user_prompt": "q"})
    rep = out["reasoning_report"]
    assert rep["report_status"] == "unavailable" and rep["llm_used"] is False
    assert rep["summary"] == "" and rep["recommended_next_steps"] == []
    assert rep["unavailable_reason"].startswith("report unavailable")
    assert "fallback_grounded" not in inspect.getsource(reasoning_mod)


def test_audio_unavailable_gives_report_unavailable():
    out = ReasoningLLMAgent(config=AgentConfig(mock_llm=False)).run(
        {"audio_result": {"status": "unavailable", "unavailable_reason": "audio analysis unavailable: engine down"}})
    assert out["reasoning_report"]["report_status"] == "unavailable"
    assert "engine down" in out["reasoning_report"]["unavailable_reason"]


def test_valid_llm_answer_passes(monkeypatch):
    monkeypatch.setenv("MOCK_LLM", "false")
    answer = {"summary": "SVM (linear) reports Abnormal and SVM (RBF) reports Normal; each model reads the recording on its own.",
              "guideline_references": ["[1] ESC 2025.pdf"], "recommended_next_steps": ["Confirm with a clinician and echocardiography."],
              "disclaimer": "Educational use only, not a diagnosis.", "risk_level": "high"}
    monkeypatch.setattr(reasoning_mod, "call_ollama_chat", lambda **_: json.dumps(answer))
    rep = ReasoningLLMAgent(config=AgentConfig(mock_llm=False)).run(
        {"audio_result": _audio(monkeypatch).model_dump(), "rag_context": RAG.model_dump(), "user_prompt": "q"})["reasoning_report"]
    assert rep["report_status"] == "ok" and rep["llm_used"] is True
    assert "risk_level" not in rep


# 7 ---------------------------------------------------------------------------------------------------------
def _check(monkeypatch, summary, refs=(), steps=(), disclaimer="Educational use only."):
    e = LLMExplanation(summary=summary, guideline_references=list(refs), recommended_next_steps=list(steps), disclaimer=disclaimer)
    return check_explanation(e, _audio(monkeypatch), RAG)


@pytest.mark.parametrize("text", [
    "Overall diagnosis: the heart is abnormal based on the models.",
    "The recording is abnormal.",
    "3 of 5 models say abnormal, so this is a murmur.",
    "Most models detect a problem.",
    "L'enregistrement est anormal selon l'analyse.",
])
def test_guardrail_rejects_combined_diagnosis(monkeypatch, text):
    assert not _check(monkeypatch, text).ok


def test_guardrail_rejects_contradiction(monkeypatch):
    r = _check(monkeypatch, "SVM (RBF) classifies the recording as abnormal, which needs follow-up.")
    assert any("contradicts SVM (RBF)" in v for v in r.violations)


def test_guardrail_rejects_doses(monkeypatch):
    assert not _check(monkeypatch, "Each model is reported separately here.", steps=["Give furosemide 40 mg/day."]).ok


def test_guardrail_keeps_only_retrieved_citations_and_adds_disclaimer(monkeypatch):
    r = _check(monkeypatch, "Each model is reported separately here.", refs=["[1] ESC 2025.pdf", "[7] Made-up.pdf", "AHA 2020"], disclaimer="")
    assert r.ok
    assert r.explanation.guideline_references == ["[1] ESC 2025.pdf"]
    assert r.explanation.disclaimer
    assert any("dropped citation" in n for n in r.notes)


# carried over from the removed test_onnx_best_model.py ------------------------------------------------------
def test_prompt_contains_the_retrieved_passages(monkeypatch):
    prompt = build_reasoning_prompt(_audio(monkeypatch), RAG, "What do the ESC guidelines say?")
    assert "[1] ESC 2025.pdf" in prompt and "Echocardiography is the key diagnostic tool." in prompt
    assert "[2] Auscultation.pdf" in prompt


def test_graph_state_keeps_keys_the_next_agents_read():
    from agents.state.agent_state import AgentState

    for k in ("audio_result", "rag_context_obj", "reasoning_report", "errors", "trace"):
        assert k in AgentState.__annotations__, k  # LangGraph drops undeclared keys between nodes


# Phrasings seen in real LLM answers on 2026-12-01 that the first guardrail version let through -------------
@pytest.mark.parametrize("text", [
    "Five heart sound classifiers yield mixed results, with four indicating abnormality and one normal.",
    "Five heart-sound classifiers yield mixed results, with three indicating abnormal findings and two normal ones.",
    "Five heart sound classifiers yield consistent abnormal findings.",
    "Five heart sound classifiers yield mixed but predominantly abnormal results, suggesting a valvular or cardiac issue.",
    "All five classifiers flagged the recording as abnormal.",
    "Les résultats évoquent une valvulopathie.",
])
def test_guardrail_rejects_vote_counts_and_pooled_inference(monkeypatch, text):
    assert not _check(monkeypatch, text).ok, text


@pytest.mark.parametrize("text", [
    "Five heart sound classifiers yield mixed results; each reads the recording on its own.",
    "SVM (linear) reports Abnormal and SVM (RBF) reports Normal. VGG16 was selected by the benchmark, which is not a final verdict.",
    "The benchmark selection is not a combined result. Confirm findings with a clinician.",
])
def test_guardrail_allows_per_model_descriptions(monkeypatch, text):
    assert _check(monkeypatch, text).ok, _check(monkeypatch, text).violations


def test_opening_sentence_lists_each_model_and_passes_the_guardrail(monkeypatch):
    from agents.prompts.templates import opening_sentence

    a = _audio(monkeypatch)
    for lang in ("en", "fr"):
        s = opening_sentence(a, lang)
        for m in a.models:
            assert m.model_name in s
        assert _check(monkeypatch, s).ok, (lang, _check(monkeypatch, s).violations)
    assert opening_sentence(a, "en") in build_reasoning_prompt(a, RAG, "What does it mean?")
