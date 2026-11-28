"""ReasoningLLMAgent node: bilingual (EN/FR) synthesis with Pydantic v2 guardrails."""

from __future__ import annotations

import json
import os
from typing import Any, Literal

import httpx

from agents.configs.settings import AgentConfig
from agents.prompts.templates import REASONING_SYSTEM_PROMPT, build_reasoning_prompt, detect_language
from agents.schemas.models import (
    EDUCATIONAL_DISCLAIMER,
    AudioAnalysisResult,
    ClinicalReasoningReport,
    RAGContextResult,
)
from agents.shared.utils import append_trace
from agents.state.graph_state import CardioAgentState
from agents.tools.clients import call_ollama_chat


EDUCATIONAL_DISCLAIMER_FR = (
    "Prototype éducatif d'aide à la décision clinique uniquement. Ce n'est pas un dispositif médical ; "
    "les résultats doivent être confirmés par un cardiologue et une échocardiographie transthoracique (ETT)."
)


def _deterministic_grounded_report(
    audio_result: AudioAnalysisResult,
    rag_context: RAGContextResult,
    *,
    language: Literal["en", "fr"] = "en",
) -> ClinicalReasoningReport:
    """Produce a deterministic guideline-grounded report in EN or FR when llm-server is offline."""
    sources = sorted({chunk.source for chunk in rag_context.retrieved_chunks}) or ["ESC_2021_VHD_Guidelines"]

    if language == "fr":
        timing_fr = {
            "systolic": "systolique",
            "diastolic": "diastolique",
            "continuous": "continu",
            "normal": "normal",
            "unknown": "indéterminé",
        }.get(audio_result.suspected_timing, audio_result.suspected_timing)

        if audio_result.prediction == "abnormal":
            risk_level: Literal["low", "moderate", "high"] = "high" if audio_result.confidence >= 0.85 else "moderate"
            if audio_result.suspected_timing == "systolic":
                conditions = [
                    "Rétrécissement aortique (souffle mésosystolique éjectionnel)",
                    "Insuffisance mitrale ou tricuspide (souffle holosystolique)",
                ]
            elif audio_result.suspected_timing == "diastolic":
                conditions = [
                    "Insuffisance aortique (souffle protodiastolique doux)",
                    "Rétrécissement mitral (roulement diastolique)",
                ]
            else:
                conditions = ["Souffle cardiaque ou valvulopathie suspectée nécessitant un bilan"]

            summary = (
                f"L'analyse PCG a détecté un bruit cardiaque anormal de type {timing_fr} "
                f"(confiance {audio_result.confidence:.0%}, source : {audio_result.source}). "
                "Conformément aux recommandations d'auscultation cardiaque et ESC, une confirmation par "
                "échocardiographie transthoracique (ETT) est indiquée."
            )
            next_steps = [
                "Prescrire une échocardiographie transthoracique (ETT) en première intention.",
                "Réaliser une auscultation cardiaque ciblée (foyers aortique, mitral, irradiations) et un ECG 12 dérivations.",
                "Orienter vers un cardiologue selon les symptômes et la sévérité hémodynamique.",
            ]
        else:
            risk_level = "low"
            conditions = ["Aucun souffle pathologique détecté lors du dépistage PCG"]
            summary = (
                f"Le dépistage PCG classe l'enregistrement comme normal "
                f"(confiance {audio_result.confidence:.0%}, source : {audio_result.source}). "
                "Les bruits B1 et B2 ne présentent pas d'anomalie évidente."
            )
            next_steps = [
                "Corréler avec l'examen clinique et les antécédents du patient.",
                "Envisager une auscultation spécialisée ou une ETT uniquement si des symptômes persistent.",
            ]

        return ClinicalReasoningReport(
            summary=summary,
            risk_level=risk_level,
            suspected_conditions=conditions,
            guideline_references=sources,
            recommended_next_steps=next_steps,
            disclaimer=EDUCATIONAL_DISCLAIMER_FR,
            grounded=True,
        )

    # English grounded output
    if audio_result.prediction == "abnormal":
        risk_level = "high" if audio_result.confidence >= 0.85 else "moderate"
        timing = audio_result.suspected_timing
        if timing == "systolic":
            conditions = [
                "Aortic stenosis (crescendo-decrescendo midsystolic murmur)",
                "Mitral or tricuspid regurgitation (holosystolic murmur)",
            ]
        elif timing == "diastolic":
            conditions = [
                "Aortic regurgitation (early diastolic decrescendo murmur)",
                "Mitral stenosis (mid-diastolic rumble)",
            ]
        else:
            conditions = ["Suspected structural or valvular heart murmur requiring workup"]

        summary = (
            f"PCG analysis flagged an abnormal {timing} heart sound "
            f"(confidence {audio_result.confidence:.0%}, source: {audio_result.source}). "
            "Per ESC Valvular Heart Disease guidelines and retrieved auscultation references, "
            "abnormal murmurs require targeted echocardiographic confirmation."
        )
        next_steps = [
            "Order transthoracic echocardiography (TTE) as first-line imaging (ESC Class I, Level B).",
            "Perform focused cardiac auscultation and 12-lead ECG.",
            "Refer to cardiology if symptoms or structural abnormality are present.",
        ]
    else:
        risk_level = "low"
        conditions = ["No pathological murmur detected on automated PCG screening"]
        summary = (
            f"PCG screening classified the recording as normal "
            f"(confidence {audio_result.confidence:.0%}, source: {audio_result.source}). "
            "S1/S2 intervals appear unremarkable."
        )
        next_steps = [
            "Correlate with clinical history and physical examination.",
            "Repeat auscultation or TTE only if clinical symptoms persist.",
        ]

    return ClinicalReasoningReport(
        summary=summary,
        risk_level=risk_level,
        suspected_conditions=conditions,
        guideline_references=sources,
        recommended_next_steps=next_steps,
        disclaimer=EDUCATIONAL_DISCLAIMER,
        grounded=True,
    )


class ReasoningLLMAgent:
    """Calls local Ollama LLM server (EN/FR) and enforces ClinicalReasoningReport schema."""

    def __init__(self, config: AgentConfig | None = None):
        self.config = config or AgentConfig()

    def _is_mock_llm(self) -> bool:
        if os.getenv("MOCK_LLM", "").strip().lower() in {"1", "true", "yes", "on"}:
            return True
        return self.config.mock_llm

    def run(self, state: CardioAgentState | dict[str, Any]) -> dict[str, Any]:
        if "audio_result" in state and state["audio_result"]:
            audio_result = AudioAnalysisResult.model_validate(state["audio_result"])
        else:
            label = str(state.get("audio_prediction_label", "Abnormal")).lower()
            audio_result = AudioAnalysisResult(
                prediction="abnormal" if label == "abnormal" else "normal",
                confidence=float(state.get("audio_confidence", 0.91)),
                suspected_timing="systolic" if label == "abnormal" else "normal",
                model_used=str(state.get("audio_model_name", "mock_pcg_ensemble")),
                source="mock",
            )

        raw_rag = state.get("rag_context_obj") or state.get("rag_context")
        if isinstance(raw_rag, dict):
            rag_context = RAGContextResult.model_validate(raw_rag)
        else:
            rag_context = RAGContextResult(
                query=str(state.get("user_prompt") or state.get("patient_context") or "PCG"),
                retrieved_chunks=[],
                summary=str(raw_rag or ""),
            )

        patient_context = state.get("patient_context") or state.get("user_prompt") or ""
        lang = detect_language(patient_context)

        if not self._is_mock_llm():
            user_prompt = build_reasoning_prompt(
                audio_result,
                rag_context,
                patient_context,
            )
            try:
                raw_json = call_ollama_chat(
                    ollama_base_url=self.config.ollama_base_url,
                    model=self.config.llm_model,
                    system_prompt=REASONING_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    timeout_s=self.config.http_timeout_s,
                )
                parsed = json.loads(raw_json)
                report = ClinicalReasoningReport.model_validate(parsed)
                return {
                    "reasoning_report": report.model_dump(),
                    "clinical_summary": report.summary,
                    "llm_reasoning": report.summary,
                    "recommendations": report.recommended_next_steps,
                    "confidence_assessment": "high" if report.risk_level == "high" else "medium",
                    "trace": append_trace(
                        state,
                        "reasoning_llm_agent",
                        "ok",
                        {"source": "ollama", "language": lang},
                    ),
                }
            except (httpx.RequestError, httpx.HTTPStatusError, ValueError, Exception) as exc:
                errors = list(state.get("errors") or [])
                errors.append(f"reasoning_llm_fallback: {exc}")
                report = _deterministic_grounded_report(audio_result, rag_context, language=lang)
                return {
                    "reasoning_report": report.model_dump(),
                    "clinical_summary": report.summary,
                    "llm_reasoning": report.summary,
                    "recommendations": report.recommended_next_steps,
                    "confidence_assessment": "high" if report.risk_level == "high" else "medium",
                    "errors": errors,
                    "trace": append_trace(
                        state,
                        "reasoning_llm_agent",
                        "fallback_grounded",
                        {"error": str(exc), "language": lang},
                    ),
                }

        report = _deterministic_grounded_report(audio_result, rag_context, language=lang)
        return {
            "reasoning_report": report.model_dump(),
            "clinical_summary": report.summary,
            "llm_reasoning": report.summary,
            "recommendations": report.recommended_next_steps,
            "confidence_assessment": "high" if report.risk_level == "high" else "medium",
            "trace": append_trace(state, "reasoning_llm_agent", "mock_grounded", {"language": lang}),
        }


def reasoning_agent_sync(state: dict[str, Any]) -> dict[str, Any]:
    """LangGraph sync node compatible with agents/graph/cardio_graph.py."""
    return ReasoningLLMAgent().run(state)


async def reasoning_agent_node(state: dict[str, Any]) -> dict[str, Any]:
    """LangGraph async node wrapper."""
    import asyncio

    return await asyncio.to_thread(reasoning_agent_sync, state)
