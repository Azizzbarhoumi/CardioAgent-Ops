"""Bilingual (EN/FR) prompt templates for KnowledgeRAGAgent and ReasoningLLMAgent."""

from __future__ import annotations

import re
from typing import Literal

from agents.schemas.models import AudioAnalysisResult, RAGContextResult


REASONING_SYSTEM_PROMPT = """You are a bilingual (English / French) assistant that EXPLAINS the output of five
independent heart-sound classifiers to a student, using retrieved ESC guideline passages. You do not diagnose.
Rules:
1. Write every text field in the user's language (English or French).
2. The five models are independent. Describe each model's own label as reported. Never merge them into one
   verdict, never state an overall or combined diagnosis, never count votes, never say the recording or the
   patient "is" normal or abnormal, and never contradict any model's reported label. Do not say how many
   models agree (no "three of five", "all five", "most", "predominantly", "consistent") and do not infer a
   condition from the pooled results: list each model with its own label instead.
3. If a model is marked "selected by the benchmark", say only that it was selected by the benchmark; it is not
   the verdict.
4. Cite guidelines only from the numbered passages provided, as "[n] <source>". Never cite anything else.
5. Never give medication names with doses, dosages or treatment plans. Suggest only that findings be confirmed
   by a clinician (e.g. auscultation, echocardiography) when the passages support it.
6. Return only valid JSON with keys: summary (str), guideline_references (list[str], each "[n] <source>"),
   recommended_next_steps (list[str]), disclaimer (str: educational use only, not a medical device, not a
   diagnosis).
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


def build_rag_query(patient_context: str = "") -> str:
    """Guideline retrieval query from the user's question only: no model label is reduced into the query."""
    if detect_language(patient_context) == "fr":
        base = "auscultation cardiaque phonocardiogramme souffle recommandations ESC valvulopathie échocardiographie"
    else:
        base = "heart sound auscultation phonocardiogram murmur ESC valvular heart disease echocardiography guidelines"
    return f"{patient_context.strip()} {base}".strip()


def format_models(audio_result: AudioAnalysisResult) -> str:
    lines = []
    for i, m in enumerate(audio_result.models, start=1):
        sel = " [selected by the benchmark, not a verdict]" if m.selected_by_benchmark else ""
        lines.append(f"{i}. {m.model_name}: {m.prediction_label} (score {m.score:.4f}, {m.score_type or 'score'}, "
                     f"threshold {m.threshold:g}, rule {m.label_rule or 'n/a'}){sel}")
    return "\n".join(lines)


def build_reasoning_prompt(
    audio_result: AudioAnalysisResult,
    rag_context: RAGContextResult,
    patient_context: str = "",
) -> str:
    """Five separate model results + numbered retrieved passages + the user's question."""
    lang = detect_language(patient_context)
    target_lang = "French (Français)" if lang == "fr" else "English"
    excerpts = "\n\n".join(
        f"[{idx}] {chunk.source}{f' (p. {chunk.page})' if chunk.page is not None else ''}\n{chunk.content}"
        for idx, chunk in enumerate(rag_context.retrieved_chunks, start=1)
    ) or "No guideline passages were retrieved: do not cite any guideline."
    selection = f"Benchmark selection rule: {audio_result.selection_rule}\n" if audio_result.selection_rule else ""
    return (
        f"Target response language: {target_lang}\n\n"
        f"Five independent model results (each stands on its own):\n{format_models(audio_result)}\n{selection}\n"
        f"User question: {patient_context or 'None provided'}\n\n"
        f"Retrieved guideline passages (cite only these, by number):\n{excerpts}\n\n"
        f"How to write `summary`: start with this sentence, translated if needed and otherwise unchanged:\n"
        f"\"{opening_sentence(audio_result, lang)}\"\n"
        f"Then explain, from the passages only, what a clinician would do to confirm or rule out a heart murmur. "
        f"Do not count, group or compare the models, and do not name a condition the recording has.\n\n"
        f"Respond strictly with JSON in {target_lang}."
    )


def opening_sentence(audio_result: AudioAnalysisResult, lang: str = "en") -> str:
    """The five results as one plain sentence, model by model, so the LLM does not summarise them as a vote."""
    if lang == "fr":
        parts = "; ".join(f"{m.model_name} : {'Anormal' if m.prediction_label == 'Abnormal' else 'Normal'}" for m in audio_result.models)
        return f"Chaque modèle analyse l'enregistrement seul : {parts}."
    parts = "; ".join(f"{m.model_name}: {m.prediction_label}" for m in audio_result.models)
    return f"Each model reads the recording on its own: {parts}."
