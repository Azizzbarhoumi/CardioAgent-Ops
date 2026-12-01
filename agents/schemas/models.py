"""Pydantic v2 anti-hallucination schemas for inter-agent contracts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


EDUCATIONAL_DISCLAIMER = (
    "Educational clinical decision-support prototype only. Not a medical device; "
    "findings must be confirmed by a cardiologist and transthoracic echocardiography."
)


class ModelPrediction(BaseModel):
    """One of the five independent audio models, exactly as the audio-engine returned it."""

    model_key: str
    model_name: str
    prediction_label: Literal["Normal", "Abnormal"]
    score: float
    score_type: str | None = None
    threshold: float
    label_rule: str | None = None
    selected_by_benchmark: bool = False


class AudioAnalysisResult(BaseModel):
    """AudioAgent output: the five model results kept separate, no combined label, no derived confidence.

    status="unavailable" means no analysis was produced (engine down, no WAV); `models` is then empty.
    simulated=True only in explicit MOCK_AUDIO mode, and every consumer must show it as simulated.
    """

    status: Literal["ok", "unavailable"] = "ok"
    simulated: bool = False
    models: list[ModelPrediction] = Field(default_factory=list)
    selected_model_key: str | None = None
    selection_rule: str | None = None
    unavailable_reason: str | None = None
    filename: str | None = None
    duration_s: float | None = None


class RAGGuidelineChunk(BaseModel):
    """Single retrieved clinical guideline excerpt."""

    source: str
    section: str = ""
    score: float = Field(ge=0.0, le=1.0)
    content: str = Field(min_length=1)
    page: int | None = None


class RAGContextResult(BaseModel):
    """Validated output from KnowledgeRAGAgent."""

    query: str = Field(min_length=1)
    retrieved_chunks: list[RAGGuidelineChunk] = Field(default_factory=list)
    summary: str = ""


class ClinicalReasoningReport(BaseModel):
    """Strict Pydantic v2 guardrail schema for ReasoningLLMAgent output."""

    summary: str = Field(min_length=10)
    risk_level: Literal["low", "moderate", "high"]
    suspected_conditions: list[str] = Field(default_factory=list)
    guideline_references: list[str] = Field(default_factory=list)
    recommended_next_steps: list[str] = Field(min_length=1)
    disclaimer: str = EDUCATIONAL_DISCLAIMER
    grounded: bool = True

    @field_validator("disclaimer")
    @classmethod
    def ensure_non_diagnostic_disclaimer(cls, value: str) -> str:
        if not value.strip():
            return EDUCATIONAL_DISCLAIMER
        return value


class LLMExplanation(BaseModel):
    """What the agent accepts from the LLM. Extra keys (e.g. risk_level, suspected_conditions from the
    fine-tuning format) are ignored and never shown: the report carries no combined diagnosis."""

    model_config = {"extra": "ignore"}

    summary: str = Field(min_length=10)
    guideline_references: list[str] = Field(default_factory=list)
    recommended_next_steps: list[str] = Field(default_factory=list)
    disclaimer: str = ""

