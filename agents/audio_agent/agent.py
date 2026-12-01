"""AudioAgent node: the five independent model results from the audio-engine, kept separate.

Contract:
- each model keeps its own label, score, score type and threshold; there is no combined label, no vote
  and no derived "confidence";
- the model chosen by the benchmark (the ONNX export, `GET /onnx_model`) is only *marked*
  `selected_by_benchmark`; it is never presented as the verdict;
- simulated output exists only when MOCK_AUDIO is set explicitly and always carries `simulated=True`;
- when the audio-engine is unreachable or no WAV is given, the result is status="unavailable",
  never a made-up prediction.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import httpx

from agents.configs.settings import AgentConfig
from agents.schemas.models import AudioAnalysisResult, ModelPrediction
from agents.shared.utils import append_trace
from agents.state.agent_state import AgentState
from agents.state.graph_state import CardioAgentState
from agents.tools.clients import get_onnx_model_meta, post_audio_to_engine

SIMULATED_MODELS = [
    ModelPrediction(model_key="simulated_a", model_name="Simulated model A", prediction_label="Abnormal",
                    score=0.5, score_type="decision_score", threshold=0.0, label_rule="decision_score > 0"),
    ModelPrediction(model_key="simulated_b", model_name="Simulated model B", prediction_label="Normal",
                    score=0.2, score_type="probability", threshold=0.5, label_rule="P(abnormal) >= threshold"),
]


def models_from_engine(payload: dict[str, Any], selected_key: str | None = None) -> list[ModelPrediction]:
    """Map the audio-engine /analyze_pcg results 1:1, without changing any value."""
    out = []
    for r in payload.get("results") or []:
        label = r.get("prediction_label")
        if label not in ("Normal", "Abnormal"):
            label = "Abnormal" if int(r.get("prediction", 0)) == 1 else "Normal"
        key = str(r.get("model_key") or r.get("model_name"))
        out.append(ModelPrediction(
            model_key=key,
            model_name=str(r.get("model_name") or key),
            prediction_label=label,
            score=float(r.get("score", r.get("confidence_or_score"))),
            score_type=r.get("score_type"),
            threshold=float(r.get("threshold", 0.0)),
            label_rule=r.get("label_rule"),
            selected_by_benchmark=bool(selected_key) and key == selected_key,
        ))
    return out


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _state_update(state: dict[str, Any], result: AudioAnalysisResult, status: str, detail: dict[str, Any],
                  errors: list[str] | None = None, raw: dict[str, Any] | None = None) -> dict[str, Any]:
    update: dict[str, Any] = {
        "audio_result": result.model_dump(),
        "audio_analysis": raw or {"duration_s": result.duration_s},
        "trace": append_trace(state, "audio_agent", status, detail),
    }
    if errors is not None:
        update["errors"] = errors
    return update


class AudioAgent:
    def __init__(self, config: AgentConfig | None = None):
        self.config = config or AgentConfig()

    def _mock_requested(self, state: dict[str, Any]) -> bool:
        return state.get("mock_audio") is True or _env_flag("MOCK_AUDIO") or self.config.mock_audio

    def run(self, state: CardioAgentState | AgentState) -> dict[str, Any]:
        filename = state.get("filename") or "recording.wav"
        if self._mock_requested(state):
            result = AudioAnalysisResult(status="ok", simulated=True, models=SIMULATED_MODELS, filename=filename,
                                         selection_rule="simulated (MOCK_AUDIO): not a real analysis")
            return _state_update(state, result, "simulated", {"source": "MOCK_AUDIO"})

        wav_bytes = state.get("wav_bytes")
        if not wav_bytes and state.get("wav_path"):
            path = Path(state["wav_path"])
            if path.is_file():
                wav_bytes, filename = path.read_bytes(), path.name
        errors = list(state.get("errors") or [])
        if not wav_bytes:
            result = AudioAnalysisResult(status="unavailable", filename=filename,
                                         unavailable_reason="audio analysis unavailable: no WAV recording was provided")
            errors.append("audio_unavailable: no WAV payload")
            return _state_update(state, result, "unavailable", {"reason": "no_audio_payload"}, errors)

        try:
            payload = post_audio_to_engine(audio_engine_url=self.config.audio_engine_url, filename=filename,
                                           wav_bytes=wav_bytes, timeout_s=self.config.http_timeout_s)
        except (httpx.RequestError, httpx.HTTPStatusError, ValueError) as exc:
            result = AudioAnalysisResult(status="unavailable", filename=filename,
                                         unavailable_reason=f"audio analysis unavailable: audio-engine error ({exc})")
            errors.append(f"audio_unavailable: {exc}")
            return _state_update(state, result, "unavailable", {"error": str(exc)}, errors)

        selected_key, selection_rule = None, None
        try:
            meta = get_onnx_model_meta(audio_engine_url=self.config.audio_engine_url, timeout_s=self.config.http_timeout_s)
            selected_key, selection_rule = meta.get("model_key"), meta.get("selection")
        except (httpx.RequestError, httpx.HTTPStatusError, ValueError, KeyError) as exc:
            errors.append(f"benchmark_selection_unknown: {exc}")

        models = models_from_engine(payload, selected_key)
        if not models:
            result = AudioAnalysisResult(status="unavailable", filename=filename,
                                         unavailable_reason="audio analysis unavailable: the audio-engine returned no model results")
            errors.append("audio_unavailable: empty results")
            return _state_update(state, result, "unavailable", {"reason": "empty_results"}, errors, payload)

        result = AudioAnalysisResult(status="ok", models=models, selected_model_key=selected_key,
                                     selection_rule=selection_rule, filename=payload.get("filename") or filename,
                                     duration_s=payload.get("duration_s"))
        return _state_update(state, result, "ok", {"source": "audio-engine", "models": len(models)}, errors, payload)


def audio_agent_sync(state: AgentState) -> dict[str, Any]:
    return AudioAgent().run(state)


async def audio_agent_node(state: AgentState) -> dict[str, Any]:
    return await asyncio.to_thread(audio_agent_sync, state)
