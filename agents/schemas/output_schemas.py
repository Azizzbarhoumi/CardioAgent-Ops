"""Pydantic v2 output schemas — anti-hallucination guardrails.

Every agent's output is validated against one of these schemas before
the state is updated.  This ensures structured, type-safe data flows
and catches malformed LLM responses early.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


# ── AudioAgent output schema ──────────────────────────────────────────


class ModelPredictionOut(BaseModel):
    """One audio model's own result, unchanged."""

    model_key: str
    model_name: str
    prediction_label: str = Field(..., pattern=r"^(Normal|Abnormal)$")
    score: float
    score_type: str | None = None
    threshold: float
    label_rule: str | None = None
    selected_by_benchmark: bool = False


class AudioAnalysisResult(BaseModel):
    """The five independent model results. No combined label, no derived confidence."""

    status: str = Field(..., pattern=r"^(ok|unavailable)$")
    simulated: bool = False
    models: list[ModelPredictionOut] = Field(default_factory=list)
    selected_model_key: str | None = None
    selection_rule: str | None = None
    unavailable_reason: str | None = None
    duration_s: float | None = None


# ── KnowledgeRAG-Agent output schema ──────────────────────────────────


class RAGSource(BaseModel):
    """A single RAG retrieval source."""

    text: str = Field(..., min_length=1, description="Chunk text content.")
    source: str = Field(..., min_length=1, description="Document source identifier.")
    score: float = Field(..., ge=0.0, le=1.0, description="Cosine similarity score.")


class RAGOutput(BaseModel):
    """Validated output of the KnowledgeRAG-Agent."""

    context: str = Field(
        default="",
        description="Formatted context string for the LLM prompt.",
    )
    sources: list[RAGSource] = Field(
        default_factory=list,
        description="Individual retrieval hits with scores.",
    )
    num_sources: int = Field(
        ..., ge=0,
        description="Number of retrieved guideline chunks.",
    )


# ── ReasoningLLM-Agent output schema ──────────────────────────────────


class ClinicalReasoning(BaseModel):
    """The explanation report. report_status: ok (real LLM answer, passed the guardrails), no_llm (explicit
    MOCK_LLM: per-model results and passages only) or unavailable (no invented text)."""

    report_status: str = Field(..., pattern=r"^(ok|no_llm|unavailable)$")
    llm_used: bool
    unavailable_reason: str | None = None
    clinical_summary: str = ""
    recommendations: list[str] = Field(default_factory=list)
    guideline_references: list[str] = Field(default_factory=list)
    disclaimer: str = Field(..., min_length=10)
    guardrail_notes: list[str] = Field(default_factory=list)


# ── Full pipeline output (returned to API Gateway) ────────────────────


SIMULATED_BANNER = "Simulated, not a real analysis."


class PipelineOutput(BaseModel):
    """Complete validated output of the 3-agent pipeline."""

    audio_result: AudioAnalysisResult
    rag_output: RAGOutput
    clinical_reasoning: ClinicalReasoning
    simulated: bool = False
    banner: str | None = None
    llm_model: str | None = None
    llm_model_note: str | None = None
    errors: list[str] = Field(default_factory=list)
