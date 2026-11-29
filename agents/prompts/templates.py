"""Bilingual (EN/FR) prompt templates for KnowledgeRAGAgent and ReasoningLLMAgent."""

from __future__ import annotations

import re
from typing import Literal

from agents.schemas.models import AudioAnalysisResult, RAGContextResult


REASONING_SYSTEM_PROMPT = """You are a bilingual (English / French) cardiology clinical decision-support assistant.
You can read retrieved ESC and cardiac auscultation guidelines written in either English or French.
Synthesize the phonocardiogram (PCG) analysis and retrieved guideline excerpts into a strict JSON object.
Rules:
1. Detect the user's language (English or French) from the prompt / patient context and write ALL text fields (`summary`, `suspected_conditions`, `recommended_next_steps`, `disclaimer`) in that exact language.
2. Never invent diagnoses, metrics, or guideline citations not supported by the provided audio result and RAG context.
3. Always return valid JSON matching keys:
   summary, risk_level ("low"|"moderate"|"high"), suspected_conditions (list[str]),
   guideline_references (list[str]), recommended_next_steps (list[str]), disclaimer (str), grounded (bool).
4. Keep `risk_level` strictly one of "low", "moderate", or "high".
5. Include a non-diagnostic educational disclaimer in the user's language.
"""

_FRENCH_MARKERS = {
    "souffle",
    "cardiaque",
    "rétrécissement",
    "retrecissement",
    "aortique",
    "mitrale",
    "systolique",
    "diastolique",
    "auscultation",
    "échocardiographie",
    "echocardiographie",
    "ett",
    "dyspnée",
    "dyspnee",
    "patient",
    "patiente",
    "chez",
    "avec",
    "pour",
    "symptômes",
    "symptomes",
    "bruit",
    "bruits",
    "anormal",
    "normale",
    "valvulopathie",
}


def detect_language(text: str) -> Literal["fr", "en"]:
    """Detect whether a clinical prompt/query is French or English."""
    if not text or not text.strip():
        return "en"
    lowered = text.lower()
    if any(ch in lowered for ch in "éèêëàâùûîïôçœ"):
        return "fr"
    tokens = set(re.findall(r"[a-z]+", lowered))
    fr_hits = len(tokens & _FRENCH_MARKERS)
    if fr_hits >= 2:
        return "fr"
    # Disambiguate single-word overlap like "patient" by checking French function words.
    if fr_hits == 1 and bool(tokens & {"le", "la", "les", "de", "du", "des", "un", "une", "et", "sur"}):
        return "fr"
    return "en"


def build_rag_query(audio_result: AudioAnalysisResult, patient_context: str = "") -> str:
    """Build a focused ESC guideline retrieval query from AudioAgent output and user context."""
    lang = detect_language(patient_context)
    if lang == "fr":
        timing_fr = {
            "systolic": "souffle systolique rétrécissement aortique",
            "diastolic": "souffle diastolique insuffisance aortique",
            "continuous": "souffle continu canal artériel",
            "normal": "auscultation cardiaque normale B1 B2",
            "unknown": "souffle cardiaque auscultation",
        }.get(audio_result.suspected_timing, "souffle cardiaque")
        parts = [
            f"phonocardiogramme PCG {audio_result.prediction}",
            timing_fr,
            "recommandations ESC ETT échocardiographie",
        ]
    else:
        timing_en = (
            f"{audio_result.suspected_timing} murmur"
            if audio_result.suspected_timing not in {"normal", "unknown"}
            else "normal S1 S2 heart sounds"
        )
        parts = [
            f"heart sound PCG {audio_result.prediction}",
            timing_en,
            "ESC valvular heart disease echocardiography guidelines",
        ]
    if patient_context.strip():
        parts.append(patient_context.strip())
    return " ".join(parts)


def build_reasoning_prompt(
    audio_result: AudioAnalysisResult,
    rag_context: RAGContextResult,
    patient_context: str = "",
) -> str:
    """Assemble grounded bilingual prompt combining PCG predictions and guideline excerpts."""
    lang = detect_language(patient_context)
    target_lang = "French (Français)" if lang == "fr" else "English"
    excerpts = "\n\n".join(
        f"[{idx}] Source: {chunk.source} ({chunk.section}, score={chunk.score:.2f})\n{chunk.content}"
        for idx, chunk in enumerate(rag_context.retrieved_chunks, start=1)
    ) or "No external guideline chunks retrieved."

    details = audio_result.raw_details or {}
    best = details.get("best_model") or {}
    lines = []
    if best:
        cv = best.get("cv_test_metrics") or {}
        cv_txt = ", ".join(f"{k}={v:.3f}" for k, v in cv.items() if isinstance(v, (int, float)))
        lines.append(
            f"- Best model (selected by cross-validation, run with ONNX Runtime): {best.get('model_name')} -> "
            f"{best.get('prediction_label')} (decision score {best.get('score', 0):.3f}, threshold {best.get('threshold')}, "
            f"rule {best.get('label_rule')})"
        )
        if cv_txt:
            lines.append(f"- Best model cross-validated test metrics: {cv_txt}")
    others = details.get("all_models") or []
    if others:
        lines.append(f"- All {len(others)} independent models: " + "; ".join(
            f"{m.get('model_name')}={m.get('prediction_label')}" for m in others))
        lines.append(f"- Models voting abnormal: {details.get('abnormal_votes', '?')}/{len(others)} (context only; "
                     "the best model's prediction is the one to explain)")
    model_block = ("\n".join(lines) + "\n") if lines else ""

    return (
        f"Target Response Language: {target_lang}\n\n"
        f"PCG Audio Analysis:\n"
        f"- Prediction: {audio_result.prediction}\n"
        f"- Confidence: {audio_result.confidence:.2f}\n"
        f"- Suspected timing: {audio_result.suspected_timing}\n"
        f"- Model source: {audio_result.model_used} ({audio_result.source})\n"
        f"{model_block}"
        f"- Patient context / query: {patient_context or 'None provided'}\n\n"
        f"Retrieved Clinical Guideline Excerpts (EN/FR):\n{excerpts}\n\n"
        f"Respond strictly with JSON in {target_lang}."
    )
