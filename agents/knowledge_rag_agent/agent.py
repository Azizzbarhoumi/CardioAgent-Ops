"""KnowledgeRAGAgent node: retrieves bilingual (EN/FR) guideline context for PCG findings."""

from __future__ import annotations

from typing import Any

from agents.configs.settings import AgentConfig
from agents.prompts.templates import build_rag_query
from agents.schemas.models import AudioAnalysisResult, RAGContextResult, RAGGuidelineChunk
from agents.shared.utils import append_trace
from agents.state.agent_state import AgentState
from agents.state.graph_state import CardioAgentState
from rag_engine.pipeline.rag_pipeline import RAGPipeline
from rag_engine.retrieval.retriever import RetrievalResult
from rag_engine.vector_store.factory import make_vector_store


def _coerce_audio_result(state: CardioAgentState | AgentState) -> AudioAnalysisResult:
    if "audio_result" in state and state["audio_result"]:
        return AudioAnalysisResult.model_validate(state["audio_result"])
    label = str(state.get("audio_prediction_label", "Abnormal")).lower()
    return AudioAnalysisResult(
        prediction="abnormal" if label == "abnormal" else "normal",
        confidence=float(state.get("audio_confidence", 0.91)),
        suspected_timing="systolic" if label == "abnormal" else "normal",
        model_used=str(state.get("audio_model_name", "mock_pcg_ensemble")),
        source="mock",
    )


class KnowledgeRAGAgent:
    """Queries the multilingual ESC guideline RAG pipeline (Chroma by default; Qdrant via RAG_VECTOR_STORE=qdrant)."""

    def __init__(self, rag_pipeline: RAGPipeline | None = None, config: AgentConfig | None = None):
        self.config = config or AgentConfig()
        if rag_pipeline is not None:
            self.rag_pipeline = rag_pipeline
        else:
            from rag_engine.embeddings.embedder import Embedder

            embedder = Embedder()
            self.rag_pipeline = RAGPipeline(embedder=embedder, store=make_vector_store(embedder=embedder))

    def run(self, state: CardioAgentState | AgentState) -> dict[str, Any]:
        audio_result = _coerce_audio_result(state)
        user_query = state.get("patient_context") or state.get("user_prompt") or ""
        query = build_rag_query(audio_result, user_query)

        if not self.rag_pipeline.is_indexed:
            self.rag_pipeline.index_guidelines()

        raw_hits = self.rag_pipeline.query(query)
        chunks: list[RAGGuidelineChunk] = []
        rag_sources_dicts: list[dict[str, Any]] = []
        for hit in raw_hits:
            if isinstance(hit, RetrievalResult):
                text, source, score, meta = hit.text, hit.source, hit.score, hit.metadata or {}
            else:
                text = str(hit.get("text", ""))
                source = str(hit.get("source", "ESC_Guidelines"))
                score = float(hit.get("score", 0.0))
                meta = hit.get("metadata") or {}
            if text:
                clamped_score = max(0.0, min(1.0, float(score)))
                chunks.append(
                    RAGGuidelineChunk(
                        source=source,
                        section=str(meta.get("section", "")),
                        score=clamped_score,
                        content=text,
                    )
                )
                rag_sources_dicts.append({"text": text, "source": source, "score": clamped_score})

        summary = " | ".join(f"{c.source}: {c.section or 'guideline excerpt'}" for c in chunks)
        rag_result = RAGContextResult(query=query, retrieved_chunks=chunks, summary=summary)
        formatted_context = "\n\n---\n\n".join(
            f"[Source: {c.source} | Score: {c.score:.3f}]\n{c.content}" for c in chunks
        ) or "(No relevant guidelines found.)"

        return {
            "rag_context": rag_result.model_dump() if "audio_result" in state else formatted_context,
            "rag_context_obj": rag_result.model_dump(),
            "rag_sources": rag_sources_dicts,
            "trace": append_trace(
                state,
                "knowledge_rag_agent",
                "ok",
                {"retrieved_count": len(chunks)},
            ),
        }


_DEFAULT_AGENT: KnowledgeRAGAgent | None = None


def knowledge_agent_node(state: AgentState) -> dict[str, Any]:
    """LangGraph sync node compatible with agents/graph/cardio_graph.py.

    The agent (embedding model + vector-store client) is built once per
    process, so the ESC guidelines are indexed once, not on every request.
    """
    global _DEFAULT_AGENT
    if _DEFAULT_AGENT is None:
        _DEFAULT_AGENT = KnowledgeRAGAgent()
    return _DEFAULT_AGENT.run(state)
