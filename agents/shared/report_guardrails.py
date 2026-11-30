"""Post-LLM guardrails for the explanation report.

The LLM output is accepted only if it:
- states no combined / overall diagnosis and no vote count,
- does not contradict any individual model's reported label,
- cites only the retrieved passages (anything else is dropped and reported),
- contains no medication doses,
- carries the educational disclaimer (added if missing).
These are deterministic pattern checks: they catch the common failure shapes, not every possible phrasing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from agents.schemas.models import AudioAnalysisResult, LLMExplanation, RAGContextResult

DISCLAIMER_EN = ("Educational project only. Not a medical device; this is not a diagnosis. "
                 "Findings must be confirmed by a clinician.")
DISCLAIMER_FR = ("Projet éducatif uniquement. Ce n'est pas un dispositif médical ni un diagnostic. "
                 "Les résultats doivent être confirmés par un clinicien.")

_DOSE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s?(?:mg|mcg|µg|ug|g|ml|mL|IU|UI|units?|unités?|mmol|meq)\b(?:\s?/\s?(?:kg|day|jour|j|h|dose))?",
    re.I)
_COMBINED = [
    re.compile(p, re.I) for p in (
        r"\b(?:overall|combined|final|consensus|ensemble|majority)\b[^.]{0,40}\b(?:diagnos\w*|verdict|result|prediction|classification)\b",
        r"\b(?:the|this)\s+(?:recording|heart sound|pcg|phonocardiogram|patient)\s+(?:is|was|appears|seems)\s+(?:to be\s+)?(?:normal|abnormal|pathological|healthy)\b",
        r"\b(?:l'|le\s+|cet\s+)(?:enregistrement|bruit cardiaque|pcg|phonocardiogramme|patient)\s+est\s+(?:normal|anormal|pathologique|sain)\b",
        r"\b(?:diagnos(?:is|ed)\s+(?:of|with)|diagnostic\s+de)\b",
        r"\b\d\s*(?:/|of|out of|sur)\s*5\s+(?:models?|modèles?)\b",
        r"\b(?:most|majority of|la plupart des|majorité des)\s+(?:the\s+)?(?:models?|modèles?)\b",
        # vote counts in words ("four indicating abnormality and one normal", "three ... abnormal")
        r"\b(?:one|two|three|four|un|deux|trois|quatre)\b[^.;]{0,40}\b(?:abnormal\w*|normal|anormal\w*)\b",
        r"\ball(?: five| 5)?\s+(?:of the\s+)?(?:\w+\s+){0,3}(?:models?|classifiers?)\b[^.;]{0,30}\b(?:abnormal\w*|normal)\b",
        r"\b(?:tous les cinq|les cinq modèles)\b[^.;]{0,30}\b(?:anormal\w*|normal\w*)\b",
        # aggregate wording ("predominantly abnormal", "consistent abnormal findings")
        r"\b(?:predominantly|mostly|mainly|largely|consistent(?:ly)?|unanimous(?:ly)?|majoritairement|unanimement)\s+(?:\w+\s+)?(?:abnormal|normal|anormal\w*)\b",
        # inference drawn from the pooled results ("results ..., suggesting a valvular or cardiac issue")
        r"\b(?:results?|findings|classifiers|models|résultats)\b[^.]{0,60}\b(?:suggest\w*|indicat\w*|point\w* to|évoqu\w*)\s+(?:a|an|une?|potential|possible)\s+[^.]{0,40}\b(?:issue|problem|disease|condition|disorder|pathology|valvulopath\w*|maladie|anomalie cardiaque)\b",
    )
]
_NEGATED = re.compile(r"\b(?:not|never|no|n'est pas|pas)\s+(?:\w+\s+){0,2}$", re.I)
_LABEL_WORDS = {"normal": "Normal", "abnormal": "Abnormal", "anormal": "Abnormal", "pathological": "Abnormal"}


@dataclass
class GuardrailResult:
    explanation: LLMExplanation
    violations: list[str] = field(default_factory=list)   # reject the report
    notes: list[str] = field(default_factory=list)        # fixed automatically, reported

    @property
    def ok(self) -> bool:
        return not self.violations


def _all_text(e: LLMExplanation) -> str:
    return " \n".join([e.summary, *e.recommended_next_steps])


def check_explanation(e: LLMExplanation, audio: AudioAnalysisResult, rag: RAGContextResult,
                      language: str = "en") -> GuardrailResult:
    res = GuardrailResult(explanation=e.model_copy(deep=True))
    text = _all_text(e)

    if m := _DOSE.search(text):
        res.violations.append(f"medication dose in the report: '{m.group(0)}'")
    for pat in _COMBINED:
        hits = [m for m in pat.finditer(text) if not _NEGATED.search(text[max(0, m.start() - 25):m.start()])]
        if hits:
            res.violations.append(f"combined diagnosis or vote: '{hits[0].group(0)}'")
            break

    # Contradiction: a sentence naming a model together with a label different from that model's own label.
    for sentence in re.split(r"(?<=[.;!?])\s+|\n", text):
        low = sentence.lower()
        for m in audio.models:
            if m.model_name.lower() not in low:
                continue
            after = low.split(m.model_name.lower(), 1)[1][:60]
            words = re.findall(r"\b(abnormal|anormal|normal|pathological)\b", after)
            if words and _LABEL_WORDS[words[0]] != m.prediction_label:
                res.violations.append(f"contradicts {m.model_name} (reported {m.prediction_label}): '{sentence.strip()[:120]}'")

    # Citations: keep only references to retrieved passages ("[n] source" or the source name).
    sources = [c.source for c in rag.retrieved_chunks]
    kept = []
    for ref in e.guideline_references:
        num = re.match(r"\s*\[(\d+)\]", ref)
        valid = (num and 1 <= int(num.group(1)) <= len(sources)) or any(s and s.lower() in ref.lower() for s in sources)
        (kept if valid else res.notes).append(ref if valid else f"dropped citation not in the retrieved passages: '{ref}'")
    res.explanation.guideline_references = kept
    if len(sources) == 0 and e.guideline_references:
        res.notes.append("no passages were retrieved, so all citations were dropped")

    if not e.disclaimer.strip():
        res.explanation.disclaimer = DISCLAIMER_FR if language == "fr" else DISCLAIMER_EN
        res.notes.append("disclaimer was missing and was added")
    return res
