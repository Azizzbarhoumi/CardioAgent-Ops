"""ReasoningLLMAgent node: explains the five separate model results with the retrieved ESC passages.

States (`report_status`):
- "ok":          a real LLM answer that passed the guardrails (agents/shared/report_guardrails.py);
- "no_llm":      MOCK_LLM set explicitly; the report contains only the per-model results and the retrieved
                 passages, labelled "no LLM used";
- "unavailable": the LLM failed, timed out, returned invalid JSON, broke a guardrail, or there was no audio
                 analysis. No text is invented in that case.
"""

from __future__ import annotations

import json
import os
from typing import Any

from agents.configs.settings import AgentConfig
from agents.prompts.templates import REASONING_SYSTEM_PROMPT, build_reasoning_prompt, detect_language, format_models
from agents.schemas.models import AudioAnalysisResult, LLMExplanation, RAGContextResult
from agents.shared.report_guardrails import DISCLAIMER_EN, DISCLAIMER_FR, check_explanation
from agents.shared.utils import append_trace
from agents.state.graph_state import CardioAgentState
from agents.tools.clients import call_ollama_chat


def _report(status: str, *, language: str, summary: str = "", steps: list[str] | None = None,
            refs: list[str] | None = None, disclaimer: str = "", reason: str | None = None,
            llm_used: bool = False, notes: list[str] | None = None) -> dict[str, Any]:
    return {
        "report_status": status,
        "llm_used": llm_used,
        "unavailable_reason": reason,
        "summary": summary,
        "recommended_next_steps": steps or [],
        "guideline_references": refs or [],
        "disclaimer": disclaimer or (DISCLAIMER_FR if language == "fr" else DISCLAIMER_EN),
        "guardrail_notes": notes or [],
    }


def _no_llm_report(audio: AudioAnalysisResult, rag: RAGContextResult, language: str) -> dict[str, Any]:
    head = "Aucun LLM utilisé. Résultats par modèle :" if language == "fr" else "No LLM used. Per-model results:"
    refs = [f"[{i}] {c.source}" for i, c in enumerate(rag.retrieved_chunks, start=1)]
    return _report("no_llm", language=language, summary=f"{head}\n{format_models(audio)}", refs=refs)


class ReasoningLLMAgent:
    def __init__(self, config: AgentConfig | None = None):
        self.config = config or AgentConfig()

    def _mock_llm(self) -> bool:
        return os.getenv("MOCK_LLM", "").strip().lower() in {"1", "true", "yes", "on"} or self.config.mock_llm

    def run(self, state: CardioAgentState | dict[str, Any]) -> dict[str, Any]:
        question = state.get("patient_context") or state.get("user_prompt") or ""
        lang = detect_language(question)
        errors = list(state.get("errors") or [])
        audio = AudioAnalysisResult.model_validate(state.get("audio_result") or {
            "status": "unavailable", "unavailable_reason": "audio analysis unavailable"})
        raw_rag = state.get("rag_context_obj") or state.get("rag_context")
        rag = RAGContextResult.model_validate(raw_rag) if isinstance(raw_rag, dict) else RAGContextResult(query=question or "PCG")

        def done(report: dict[str, Any], status: str, detail: dict[str, Any]) -> dict[str, Any]:
            return {"reasoning_report": report, "errors": errors,
                    "trace": append_trace(state, "reasoning_llm_agent", status, {"language": lang, **detail})}

        if audio.status != "ok" or not audio.models:
            reason = audio.unavailable_reason or "audio analysis unavailable"
            return done(_report("unavailable", language=lang, reason=f"report unavailable: {reason}"), "unavailable", {"reason": reason})
        if self._mock_llm():
            return done(_no_llm_report(audio, rag, lang), "no_llm", {"source": "MOCK_LLM"})

        try:
            raw = call_ollama_chat(ollama_base_url=self.config.ollama_base_url, model=self.config.llm_model,
                                   system_prompt=REASONING_SYSTEM_PROMPT,
                                   user_prompt=build_reasoning_prompt(audio, rag, question),
                                   timeout_s=self.config.http_timeout_s)
            explanation = LLMExplanation.model_validate(json.loads(raw))
        except Exception as exc:  # network, timeout, invalid JSON, schema
            errors.append(f"report_unavailable: {type(exc).__name__}: {exc}")
            return done(_report("unavailable", language=lang, reason=f"report unavailable: the LLM did not return a valid answer ({type(exc).__name__})"),
                        "unavailable", {"error": str(exc)})

        checked = check_explanation(explanation, audio, rag, lang)
        if not checked.ok:
            errors.extend(f"guardrail: {v}" for v in checked.violations)
            return done(_report("unavailable", language=lang, reason="report unavailable: the LLM answer broke a guardrail ("
                                + "; ".join(checked.violations) + ")", notes=checked.notes), "guardrail_rejected",
                        {"violations": checked.violations})
        e = checked.explanation
        return done(_report("ok", language=lang, summary=e.summary, steps=e.recommended_next_steps,
                            refs=e.guideline_references, disclaimer=e.disclaimer, llm_used=True, notes=checked.notes),
                    "ok", {"source": "ollama", "model": self.config.llm_model})


def reasoning_agent_sync(state: dict[str, Any]) -> dict[str, Any]:
    return ReasoningLLMAgent().run(state)


async def reasoning_agent_node(state: dict[str, Any]) -> dict[str, Any]:
    import asyncio

    return await asyncio.to_thread(reasoning_agent_sync, state)
