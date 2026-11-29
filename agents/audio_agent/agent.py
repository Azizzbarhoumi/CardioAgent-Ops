"""AudioAgent node: queries audio-engine or falls back cleanly to MOCK_AUDIO mode."""

from __future__ import annotations

import asyncio
import math
import os
from pathlib import Path
from typing import Any

import httpx

from agents.configs.settings import AgentConfig
from agents.schemas.models import AudioAnalysisResult
from agents.shared.utils import append_trace
from agents.state.agent_state import AgentState
from agents.state.graph_state import CardioAgentState
from agents.tools.clients import post_audio_to_engine, post_audio_to_onnx


SIMULATED_PCG_RESULT = AudioAnalysisResult(
    prediction="abnormal",
    confidence=0.91,
    suspected_timing="systolic",
    model_used="mock_pcg_ensemble",
    source="mock",
    raw_details={"reason": "MOCK_AUDIO active or audio-engine offline"},
)


def _normalize_confidence(raw_value: float, confidence_type: str) -> float:
    if confidence_type == "probability":
        return max(0.0, min(1.0, float(raw_value)))
    prob = 1.0 / (1.0 + math.exp(-abs(float(raw_value))))
    return max(0.0, min(1.0, prob))


def _map_engine_response(payload: dict[str, Any]) -> AudioAnalysisResult:
    results = payload.get("results") or []
    if not results:
        return SIMULATED_PCG_RESULT.model_copy(
            update={"raw_details": {"reason": "Empty results from audio-engine; using mock fallback"}}
        )

    abnormal_votes = [r for r in results if int(r.get("prediction", 0)) == 1]
    chosen = abnormal_votes[0] if abnormal_votes else results[0]
    is_abnormal = len(abnormal_votes) > 0
    confidence = _normalize_confidence(
        chosen.get("confidence_or_score", 0.5),
        chosen.get("confidence_type", "probability"),
    )
    return AudioAnalysisResult(
        prediction="abnormal" if is_abnormal else "normal",
        confidence=round(confidence, 4),
        suspected_timing="systolic" if is_abnormal else "normal",
        model_used=str(chosen.get("model_name", "audio-engine")),
        source="audio-engine",
        raw_details={"filename": payload.get("filename"), "models_evaluated": len(results)},
    )


def summarize_models(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Compact view of the 5 independent predictions for the report and the prompt."""
    return [
        {
            "model_key": r.get("model_key"),
            "model_name": r.get("model_name"),
            "prediction_label": r.get("prediction_label"),
            "score": r.get("score", r.get("confidence_or_score")),
            "threshold": r.get("threshold"),
            "score_type": r.get("score_type"),
        }
        for r in payload.get("results") or []
    ]


def map_onnx_response(onnx: dict[str, Any], all_models: list[dict[str, Any]]) -> AudioAnalysisResult:
    """Prediction of the selected best model (ONNX); the other models are kept as context only."""
    is_abnormal = int(onnx.get("prediction", 0)) == 1
    votes = sum(1 for m in all_models if str(m.get("prediction_label", "")).lower() == "abnormal")
    return AudioAnalysisResult(
        prediction="abnormal" if is_abnormal else "normal",
        confidence=round(_normalize_confidence(onnx.get("score", 0.0), "decision_score"), 4),
        suspected_timing="systolic" if is_abnormal else "normal",
        model_used=f"{onnx.get('model_name', 'best model')} (ONNX)",
        source="audio-engine",
        raw_details={
            "best_model": onnx,
            "all_models": all_models,
            "abnormal_votes": votes,
            "models_evaluated": len(all_models),
        },
    )


class AudioAgent:
    """Produces validated PCG classification output with MOCK_AUDIO / offline fallback."""

    def __init__(self, config: AgentConfig | None = None):
        self.config = config or AgentConfig()

    def _is_mock_enabled(self, state: CardioAgentState | AgentState) -> bool:
        if state.get("mock_audio") is True:
            return True
        if os.getenv("MOCK_AUDIO", "").strip().lower() in {"1", "true", "yes", "on"}:
            return True
        return self.config.mock_audio

    def run(self, state: CardioAgentState | AgentState) -> dict[str, Any]:
        """Execute AudioAgent and return state updates for both CardioAgentState and AgentState."""
        if self._is_mock_enabled(state):
            result = SIMULATED_PCG_RESULT.model_copy()
            return {
                "audio_result": result.model_dump(),
                "audio_analysis": {"duration_s": 5.0, "sample_rate_after_resampling": 2000, **result.model_dump()},
                "audio_prediction_label": "Abnormal" if result.prediction == "abnormal" else "Normal",
                "audio_confidence": result.confidence,
                "audio_model_name": result.model_used,
                "trace": append_trace(state, "audio_agent", "mock", {"source": "MOCK_AUDIO"}),
            }

        wav_bytes = state.get("wav_bytes")
        filename = state.get("filename") or "recording.wav"
        if not wav_bytes and state.get("wav_path"):
            path = Path(state["wav_path"])
            if path.is_file():
                wav_bytes = path.read_bytes()
                filename = path.name

        if not wav_bytes:
            result = SIMULATED_PCG_RESULT.model_copy(
                update={"raw_details": {"reason": "No WAV payload supplied; automatic mock fallback"}}
            )
            return {
                "audio_result": result.model_dump(),
                "audio_analysis": {"duration_s": 5.0, "sample_rate_after_resampling": 2000, **result.model_dump()},
                "audio_prediction_label": "Abnormal",
                "audio_confidence": result.confidence,
                "audio_model_name": result.model_used,
                "trace": append_trace(state, "audio_agent", "fallback_mock", {"reason": "no_audio_payload"}),
            }

        try:
            payload = post_audio_to_engine(
                audio_engine_url=self.config.audio_engine_url,
                filename=filename,
                wav_bytes=wav_bytes,
                timeout_s=self.config.http_timeout_s,
            )
            all_models = summarize_models(payload)
            errors = list(state.get("errors") or [])
            best: dict[str, Any] = {}
            try:
                best = post_audio_to_onnx(
                    audio_engine_url=self.config.audio_engine_url,
                    filename=filename,
                    wav_bytes=wav_bytes,
                    timeout_s=self.config.http_timeout_s,
                )
                result = map_onnx_response(best, all_models)
            except (httpx.RequestError, httpx.HTTPStatusError, ValueError) as exc:
                errors.append(f"onnx_best_model_unavailable: {exc}")
                result = _map_engine_response(payload)
            return {
                "best_model": best,
                "all_models": all_models,
                "errors": errors,
                "audio_result": result.model_dump(),
                "audio_analysis": payload,
                "audio_prediction_label": "Abnormal" if result.prediction == "abnormal" else "Normal",
                "audio_confidence": result.confidence,
                "audio_model_name": result.model_used,
                "trace": append_trace(state, "audio_agent", "ok", {"source": "audio-engine"}),
            }
        except (httpx.RequestError, httpx.HTTPStatusError, ValueError) as exc:
            result = SIMULATED_PCG_RESULT.model_copy(
                update={"raw_details": {"reason": f"audio-engine unreachable ({exc}); automatic mock fallback"}}
            )
            errors = list(state.get("errors") or [])
            errors.append(f"audio_agent_fallback: {exc}")
            return {
                "audio_result": result.model_dump(),
                "audio_analysis": {"duration_s": 5.0, "sample_rate_after_resampling": 2000, **result.model_dump()},
                "audio_prediction_label": "Abnormal",
                "audio_confidence": result.confidence,
                "audio_model_name": result.model_used,
                "errors": errors,
                "trace": append_trace(state, "audio_agent", "fallback_mock", {"error": str(exc)}),
            }


def audio_agent_sync(state: AgentState) -> dict[str, Any]:
    """LangGraph sync node compatible with agents/graph/cardio_graph.py."""
    return AudioAgent().run(state)


async def audio_agent_node(state: AgentState) -> dict[str, Any]:
    """LangGraph async node wrapper."""
    return await asyncio.to_thread(audio_agent_sync, state)
