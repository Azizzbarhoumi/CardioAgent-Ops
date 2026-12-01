"""FastAPI entrypoint for the agent-orchestrator microservice (Service 4).

Exposes a ``/run_pipeline`` endpoint that accepts a .wav file and an
optional user prompt, runs the full 3-agent LangGraph pipeline, and
returns the validated :class:`PipelineOutput`.
"""

from __future__ import annotations

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from agents.graph.cardio_graph import run_pipeline
from agents.configs.settings import AgentConfig
from agents.schemas.output_schemas import (
    SIMULATED_BANNER,
    AudioAnalysisResult,
    ClinicalReasoning,
    PipelineOutput,
    RAGOutput,
    RAGSource,
)

app = FastAPI(
    title="CardioAgent-Ops Agent Orchestrator",
    description="Service 4 — LangGraph multi-agent pipeline.",
    version="0.1.0",
)


@app.post("/run_pipeline", response_model=PipelineOutput)
async def handle_run_pipeline(
    file: UploadFile = File(...),
    user_prompt: str = Form(default="Analyse this heart sound recording."),
) -> PipelineOutput:
    """Run the full AudioAgent → KnowledgeRAG → ReasoningLLM pipeline."""
    filename = file.filename or "recording.wav"
    if not filename.lower().endswith(".wav"):
        raise HTTPException(status_code=415, detail="Upload a .wav audio file.")

    wav_bytes = await file.read()
    if not wav_bytes:
        raise HTTPException(status_code=400, detail="Empty file.")

    try:
        result = await run_pipeline(wav_bytes, filename, user_prompt)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {exc}") from exc

    # Assemble validated output
    try:
        audio = result.get("audio_result") or {"status": "unavailable", "unavailable_reason": "audio analysis unavailable"}
        audio_result = AudioAnalysisResult(**{k: v for k, v in audio.items() if k != "filename"})

        # KnowledgeRAGAgent returns rag_context as a dict when audio_result is in the state; the API field is text.
        context = result.get("rag_context", "")
        if not isinstance(context, str):
            chunks = (result.get("rag_context_obj") or context or {}).get("retrieved_chunks", [])
            context = "\n\n---\n\n".join(
                f"[Source: {c.get('source')} | Score: {c.get('score', 0):.3f}]\n{c.get('content', '')}" for c in chunks)
        rag_sources = [RAGSource(**s) for s in result.get("rag_sources", [])]
        rag_output = RAGOutput(context=context, sources=rag_sources, num_sources=len(rag_sources))

        rep = result.get("reasoning_report") or {"report_status": "unavailable", "llm_used": False,
                                                  "unavailable_reason": "report unavailable", "disclaimer":
                                                  "Educational project only. Not a medical device; this is not a diagnosis."}
        clinical = ClinicalReasoning(
            report_status=rep["report_status"], llm_used=rep.get("llm_used", False),
            unavailable_reason=rep.get("unavailable_reason"), clinical_summary=rep.get("summary", ""),
            recommendations=rep.get("recommended_next_steps", []), guideline_references=rep.get("guideline_references", []),
            disclaimer=rep["disclaimer"], guardrail_notes=rep.get("guardrail_notes", []),
        )
        simulated = bool(audio_result.simulated)
        return PipelineOutput(
            audio_result=audio_result,
            rag_output=rag_output,
            clinical_reasoning=clinical,
            simulated=simulated,
            banner=SIMULATED_BANNER if simulated else None,
            llm_model=AgentConfig().llm_model if clinical.llm_used else None,
            llm_model_note=AgentConfig().llm_model_note if clinical.llm_used else None,
            errors=result.get("errors", []),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Output validation error: {exc}",
        ) from exc


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "agent-orchestrator"}

