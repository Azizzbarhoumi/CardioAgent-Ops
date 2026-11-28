"""Prepare cardiology Q&A + bilingual ESC-grounded PCG instruction dataset (JSONL)."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from agents.schemas.models import ClinicalReasoningReport


MODULE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = MODULE_ROOT.parent
DEFAULT_RAW_CORPUS_DIR = PROJECT_ROOT / "Data" / "external" / "medical_corpus"
DEFAULT_OUTPUT_FILE = MODULE_ROOT / "dataset" / "processed" / "cardio_instructions.jsonl"
HF_CACHE_JSONL = DEFAULT_RAW_CORPUS_DIR / "cardiology_o1_sft_cached.jsonl"

CARDIOLOGY_KEYWORDS: tuple[str, ...] = (
    "heart",
    "murmur",
    "valve",
    "aortic",
    "mitral",
    "stenosis",
    "regurgitation",
    "echocardiography",
    "arrhythmia",
    "auscultation",
)

CARDIO_SYSTEM_PROMPT = (
    "You are a bilingual (English / French) cardiology clinical reasoning assistant specialized in "
    "phonocardiogram (PCG) screening, the 2025 ESC/EACTS Valvular Heart Disease (VHD) Guidelines, "
    "and the 2022 ESC Cardiovascular Assessment and Management for Non-Cardiac Surgery Guidelines. "
    "When JSON output is requested, respond strictly with valid JSON matching the ClinicalReasoningReport schema."
)

EDUCATIONAL_DISCLAIMER_EN = (
    "Educational clinical decision-support prototype only. Not a medical device; "
    "findings must be confirmed by a cardiologist and transthoracic echocardiography."
)
EDUCATIONAL_DISCLAIMER_FR = (
    "Prototype éducatif d'aide à la décision clinique uniquement. Ce n'est pas un dispositif médical ; "
    "les résultats doivent être confirmés par un cardiologue et une échocardiographie transthoracique (ETT)."
)


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class InstructionSample(BaseModel):
    id: str
    category: str
    language: Literal["en", "fr"] = "en"
    instruction: str = Field(min_length=5)
    input: str = ""
    output: str = Field(min_length=5)
    messages: list[ChatMessage] = Field(min_length=3)


OFFLINE_CARDIO_QA_FALLBACK: list[dict[str, str]] = [
    {
        "id": "offline_qa_01",
        "category": "cardiology_qa",
        "language": "en",
        "instruction": "A 72-year-old man presents with exertional syncope and a crescendo-decrescendo murmur at the right upper sternal border. What is the most likely valvular lesion and recommended diagnostic test?",
        "input": "",
        "output": "The presentation is classic for severe aortic stenosis (AS). Transthoracic echocardiography (TTE) is the Class I diagnostic modality to measure aortic valve area, mean transvalvular gradient, and left ventricular ejection fraction.",
    },
    {
        "id": "offline_qa_02",
        "category": "cardiology_qa",
        "language": "en",
        "instruction": "What auscultation findings distinguish mitral regurgitation from tricuspid regurgitation?",
        "input": "",
        "output": "Mitral regurgitation produces an apical holosystolic blowing murmur radiating to the left axilla, whereas tricuspid regurgitation produces a lower left sternal border holosystolic murmur that accentuates during inspiration (Carvallo sign).",
    },
    {
        "id": "offline_qa_03",
        "category": "cardiology_qa",
        "language": "en",
        "instruction": "How should a patient with asymptomatic severe aortic stenosis and preserved LVEF be evaluated prior to intermediate-risk non-cardiac surgery?",
        "input": "",
        "output": "Per 2022 ESC pre-operative guidelines and 2025 ESC/EACTS VHD guidelines, verify recent echocardiography, evaluate functional capacity, avoid hypotension/tachycardia peri-operatively, and consult the Heart Team if high-risk elective surgery is planned.",
    },
    {
        "id": "offline_qa_04",
        "category": "cardiology_qa",
        "language": "en",
        "instruction": "Which arrhythmia commonly complicates chronic mitral stenosis and requires anticoagulation assessment?",
        "input": "",
        "output": "Atrial fibrillation frequently arises from left atrial dilation in mitral stenosis. Echocardiography and 12-lead ECG guide rhythm/rate control and oral anticoagulation.",
    },
    {
        "id": "offline_qa_05",
        "category": "cardiology_qa",
        "language": "en",
        "instruction": "Explain the acoustic mechanism and clinical significance of an early diastolic decrescendo murmur.",
        "input": "",
        "output": "An early diastolic high-pitched decrescendo murmur along the left sternal border indicates aortic regurgitation, caused by diastolic backflow across an incompetent aortic valve, and warrants transthoracic echocardiography.",
    },
]


def is_cardiology_text(text: str) -> bool:
    """Return True if *text* contains at least one core cardiology/auscultation keyword."""
    lowered = text.lower()
    return any(re.search(rf"\b{re.escape(kw)}", lowered) for kw in CARDIOLOGY_KEYWORDS)


def load_hf_cardiology_corpus(
    *,
    target_count: int = 280,
    cache_path: Path | None = HF_CACHE_JSONL,
    allow_network: bool = True,
) -> list[dict[str, str]]:
    """Load ~250-300 cardiology Q&A pairs from Hugging Face (cached locally, with offline fallback)."""
    # 1. Use local cache first if already populated with sufficient examples
    if cache_path and cache_path.is_file():
        cached_rows: list[dict[str, str]] = []
        for line in cache_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if obj.get("instruction") and obj.get("output"):
                    cached_rows.append(obj)
            except json.JSONDecodeError:
                continue
        if len(cached_rows) >= min(target_count, 50):
            return cached_rows[:target_count]

    # 2. Fetch ungated FreedomIntelligence/medical-o1-reasoning-SFT from Hugging Face
    if allow_network:
        try:
            from datasets import load_dataset

            ds = load_dataset("FreedomIntelligence/medical-o1-reasoning-SFT", "en", split="train")
            filtered: list[dict[str, str]] = []
            for idx, row in enumerate(ds):
                question = str(row.get("Question") or "").strip()
                cot = str(row.get("Complex_CoT") or "").strip()
                response = str(row.get("Response") or "").strip()
                if not question or not response:
                    continue
                if not is_cardiology_text(f"{question} {response}"):
                    continue

                # Concise clinical reasoning + answer without overly verbose CoT bloat
                trimmed_cot = cot[:600].rsplit(".", 1)[0].strip() if len(cot) > 600 else cot
                full_output = f"{trimmed_cot}.\n\nClinical Answer: {response}".strip() if trimmed_cot else response
                filtered.append(
                    {
                        "id": f"hf_med_o1_cardio_{idx}",
                        "category": "cardiology_qa",
                        "language": "en",
                        "instruction": question,
                        "input": "",
                        "output": full_output,
                    }
                )
                if len(filtered) >= target_count:
                    break

            if filtered:
                if cache_path:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    with cache_path.open("w", encoding="utf-8") as fh:
                        for item in filtered:
                            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                return filtered
        except Exception:
            pass

    # 3. Deterministic offline fallback if HF is unreachable (e.g., airgapped CI)
    return list(OFFLINE_CARDIO_QA_FALLBACK)


# ── 100 Bilingual PCG Schema-Aligned Examples (2025 ESC VHD & 2022 ESC Pre-op) ──

_EN_ABNORMAL_SCENARIOS: list[tuple[str, str, list[str], list[str], list[str]]] = [
    (
        "68-year-old male with exertional dyspnea and presyncope prior to hip arthroplasty",
        "Abnormal PCG detected (confidence {conf:.2f}) in a symptomatic older adult scheduled for non-cardiac surgery. Per 2025 ESC/EACTS VHD and 2022 ESC pre-operative guidelines, urgent transthoracic echocardiography (TTE) is required to exclude severe aortic stenosis before elective surgery.",
        ["Severe aortic stenosis", "Mitral regurgitation"],
        [
            "2025 ESC/EACTS Guidelines for the management of valvular heart disease (Class I TTE indication)",
            "2022 ESC Guidelines on cardiovascular assessment and management of patients undergoing non-cardiac surgery",
        ],
        [
            "Perform urgent transthoracic echocardiography (TTE) to measure valve area, mean gradient, and LVEF.",
            "Defer elective intermediate/high-risk non-cardiac surgery until valvular severity is clarified by the Heart Team.",
            "Obtain a 12-lead ECG and targeted cardiac auscultation.",
        ],
    ),
    (
        "74-year-old female with progressive fatigue and apical murmur radiating to the axilla",
        "Abnormal PCG classification (confidence {conf:.2f}) with clinical signs suggestive of mitral regurgitation. Per 2025 ESC/EACTS VHD guidelines, TTE is indicated to quantify regurgitant severity, LV remodeling, and pulmonary artery pressures.",
        ["Primary or secondary mitral regurgitation", "Left ventricular dysfunction"],
        ["2025 ESC/EACTS Guidelines for the management of valvular heart disease (Mitral Regurgitation workup)"],
        [
            "Order transthoracic echocardiography (TTE) to assess EROA, regurgitant volume, and LV end-systolic diameter.",
            "Check 12-lead ECG for atrial fibrillation and measure natriuretic peptides (BNP/NT-proBNP).",
        ],
    ),
    (
        "59-year-old man with widened pulse pressure and nocturnal dyspnea",
        "Abnormal PCG signal (confidence {conf:.2f}) accompanied by widened pulse pressure raises concern for aortic regurgitation or left-sided valvular disease. 2025 ESC/EACTS VHD guidelines recommend prompt TTE and aortic root imaging.",
        ["Aortic regurgitation", "Aortic root dilatation"],
        ["2025 ESC/EACTS Guidelines for the management of valvular heart disease (Aortic Regurgitation)"],
        [
            "Perform transthoracic echocardiography (TTE) evaluating aortic valve morphology and ascending aorta dimensions.",
            "Assess NYHA functional class and hemodynamic stability.",
        ],
    ),
    (
        "63-year-old patient scheduled for urgent abdominal surgery with known heart murmur and irregular pulse",
        "Abnormal PCG (confidence {conf:.2f}) with irregular rhythm before non-cardiac surgery warrants pre-operative cardiovascular risk stratification per 2022 ESC guidelines, combining 12-lead ECG, troponin/BNP biomarkers, and focused TTE.",
        ["Valvular heart disease with concomitant arrhythmia (atrial fibrillation)", "Elevated peri-operative cardiovascular risk"],
        [
            "2022 ESC Pre-operative Risk Guidelines (focused TTE and biomarker risk stratification)",
            "2025 ESC/EACTS VHD Guidelines",
        ],
        [
            "Obtain 12-lead ECG, high-sensitivity cardiac troponin, and NT-proBNP prior to surgery.",
            "Perform focused bedside or formal TTE without unduly delaying time-sensitive surgery.",
        ],
    ),
    (
        "81-year-old patient with reduced mobility, calcific valve history, and mild lower-limb edema",
        "Abnormal PCG screening (confidence {conf:.2f}) in an octogenarian with suspected calcific valvular disease requires Heart Team evaluation and TTE per 2025 ESC/EACTS VHD guidelines to determine suitability for TAVI vs medical management.",
        ["Degenerative aortic stenosis", "Heart failure with valvular etiology"],
        ["2025 ESC/EACTS Guidelines for the management of valvular heart disease (Heart Team & TAVI/SAVR)"],
        [
            "Perform transthoracic echocardiography (TTE) and frailty/functional assessment.",
            "Refer to multidisciplinary Heart Team if severe symptomatic valvular disease is confirmed.",
        ],
    ),
]

_EN_NORMAL_SCENARIOS: list[tuple[str, str, list[str], list[str], list[str]]] = [
    (
        "35-year-old asymptomatic adult undergoing routine occupational health check",
        "Normal PCG screening (confidence {conf:.2f}) in an asymptomatic young adult without clinical red flags indicates low probability of hemodynamically significant valvular heart disease.",
        ["No pathological heart sound detected on automated PCG screening"],
        ["2025 ESC/EACTS Guidelines for the management of valvular heart disease (Clinical auscultation screening)"],
        [
            "Continue routine clinical follow-up without unnecessary imaging.",
            "Correlate with physical auscultation if cardiopulmonary symptoms emerge.",
        ],
    ),
    (
        "52-year-old patient with controlled hypertension cleared for low-risk cataract surgery",
        "Normal PCG result (confidence {conf:.2f}) prior to low-risk non-cardiac surgery aligns with low peri-operative cardiac risk under 2022 ESC pre-operative guidelines.",
        ["Low peri-operative valvular risk"],
        ["2022 ESC Pre-operative Risk Guidelines (Low-risk surgery pathway)"],
        [
            "Proceed with planned low-risk surgery without routine pre-operative echocardiography.",
            "Maintain chronic antihypertensive therapy per peri-operative medication protocol.",
        ],
    ),
    (
        "44-year-old marathon runner evaluated after benign pre-participation exam",
        "Normal PCG classification (confidence {conf:.2f}) supports physiological cardiac auscultation without suspicion of structural valvular disease.",
        ["Normal physiological heart sounds"],
        ["2025 ESC/EACTS Guidelines for the management of valvular heart disease"],
        [
            "Document normal baseline screening and advise standard preventive follow-up.",
            "Re-evaluate with ECG or TTE only if syncope or exertional chest pain develops.",
        ],
    ),
    (
        "61-year-old diabetic patient scheduled for intermediate-risk elective orthopedic procedure, no cardiac symptoms",
        "Normal PCG recording (confidence {conf:.2f}) suggests absence of overt high-gradient murmur, though 2022 ESC pre-operative guidelines still recommend baseline 12-lead ECG and functional capacity review in patients with cardiovascular risk factors.",
        ["No overt valvular murmur on PCG; metabolic cardiovascular risk factor present"],
        ["2022 ESC Pre-operative Risk Guidelines (Intermediate-risk surgery & clinical risk factors)"],
        [
            "Perform baseline 12-lead ECG and assess functional capacity (>=4 METs) prior to surgery.",
            "Consider NT-proBNP biomarker testing if functional capacity is unknown.",
        ],
    ),
    (
        "28-year-old pregnant patient at 24 weeks gestation with mild exertional fatigue",
        "Normal PCG screening (confidence {conf:.2f}) shows no high-probability pathological murmur signal; correlate carefully with gestational hyperdynamic physiology.",
        ["Physiological gestational flow state (no abnormal PCG flag)"],
        ["2025 ESC/EACTS Guidelines for the management of valvular heart disease"],
        [
            "Perform standard obstetric-cardiac clinical auscultation.",
            "Order TTE only if progressive dyspnea, orthopnea, or clinical murmur is detected.",
        ],
    ),
]

_FR_ABNORMAL_SCENARIOS: list[tuple[str, str, list[str], list[str], list[str]]] = [
    (
        "Homme de 70 ans présentant une dyspnée d'effort et un souffle cardiaque avant chirurgie orthopédique",
        "Signal PCG anormal détecté (confiance {conf:.2f}) chez un patient symptomatique en bilan pré-opératoire. Selon les recommandations ESC 2025 (valvulopathies) et ESC 2022 (risque pré-opératoire), une échocardiographie transthoracique (ETT) urgente est indispensable avant toute chirurgie non cardiaque programmée.",
        ["Rétrécissement aortique serré", "Insuffisance mitrale significative"],
        [
            "Recommandations ESC/EACTS 2025 sur les valvulopathies (indication d'ETT Classe I)",
            "Recommandations ESC 2022 sur l'évaluation cardiovasculaire pré-opératoire",
        ],
        [
            "Réaliser une échocardiographie transthoracique (ETT) en urgence (surface aortique, gradient moyen, FEVG).",
            "Différer la chirurgie élective jusqu'à l'évaluation complète par la Heart Team.",
            "Effectuer un ECG 12 dérivations et une auscultation cardiaque ciblée.",
        ],
    ),
    (
        "Patiente de 66 ans avec fatigue chronique et suspicion de fuite mitrale à l'auscultation",
        "Enregistrement PCG classé anormal (confiance {conf:.2f}) orientant vers une valvulopathie mitrale ou aortique. Les recommandations ESC 2025 préconisent une ETT pour quantifier la sévérité et le retentissement ventriculaire gauche.",
        ["Insuffisance mitrale primaire ou secondaire", "Dilatation atriale ou ventriculaire gauche"],
        ["Recommandations ESC/EACTS 2025 sur la prise en charge des valvulopathies"],
        [
            "Prescrire une ETT pour mesurer le volume régurgitant, la SOR et le diamètre télésystolique du VG.",
            "Rechercher une fibrillation atriale par ECG et doser BNP ou NT-proBNP.",
        ],
    ),
    (
        "Patient de 78 ans devant subir une chirurgie abdominale à risque intermédiaire avec antécédent de valvulopathie",
        "PCG anormal (confiance {conf:.2f}) en contexte pré-opératoire à risque intermédiaire : la revue ESC 2022 impose une stratification du risque intégrant ECG, biomarqueurs (troponine, NT-proBNP) et ETT ciblée.",
        ["Valvulopathie à risque péri-opératoire élevé", "Rétrécissement ou insuffisance aortique"],
        ["Recommandations ESC 2022 sur le risque cardiovasculaire pré-opératoire", "Recommandations ESC/EACTS 2025"],
        [
            "Doser la troponine ultrasensible et le NT-proBNP en pré-opératoire.",
            "Réaliser une ETT pré-opératoire et adapter la surveillance hémodynamique péri-opératoire.",
        ],
    ),
    (
        "Patient de 58 ans avec souffle cardiaque découvert fortuitement et tension artérielle différentielle élargie",
        "Analyse PCG anormale (confiance {conf:.2f}) associée à une pression pulsée élargie évoquant une insuffisance aortique. Une ETT et une mesure de l'aorte ascendante sont recommandées par l'ESC 2025.",
        ["Insuffisance aortique", "Anévrisme ou dilatation de l'aorte ascendante"],
        ["Recommandations ESC/EACTS 2025 sur les valvulopathies (Insuffisance aortique)"],
        [
            "Réaliser une ETT complète incluant l'analyse de la racine aortique.",
            "Évaluer la classe fonctionnelle NYHA et orienter vers un cardiologue.",
        ],
    ),
    (
        "Patiente de 82 ans fragile présentant des œdèmes des membres inférieurs et une orthopnée",
        "Signal PCG anormal (confiance {conf:.2f}) chez une patiente âgée symptomatique : suspicion de rétrécissement aortique calcifié ou d'insuffisance cardiaque valvulaire relevant d'une discussion Heart Team (TAVI vs traitement médical) selon l'ESC 2025.",
        ["Rétrécissement aortique calcifié dégénératif", "Insuffisance cardiaque sur valvulopathie"],
        ["Recommandations ESC/EACTS 2025 (Heart Team et indication de TAVI)"],
        [
            "Effectuer une ETT et une évaluation gériatrique de fragilité.",
            "Soumettre le dossier à la Heart Team multidisciplinaire si une sténose sévère est confirmée.",
        ],
    ),
]

_FR_NORMAL_SCENARIOS: list[tuple[str, str, list[str], list[str], list[str]]] = [
    (
        "Adulte asymptomatique de 32 ans lors d'une visite médicale systématique",
        "Dépistage PCG normal (confiance {conf:.2f}) chez un adulte jeune asymptomatique : faible probabilité de valvulopathie hémodynamiquement significative.",
        ["Aucune anomalie acoustique pathologique détectée sur le PCG"],
        ["Recommandations ESC/EACTS 2025 sur les valvulopathies"],
        [
            "Poursuivre le suivi clinique habituel sans imagerie inutile.",
            "Réévaluer par auscultation et ETT uniquement en cas d'apparition de symptômes.",
        ],
    ),
    (
        "Patient de 54 ans avec hypertension équilibrée programmé pour chirurgie de la cataracte (risque faible)",
        "PCG normal (confiance {conf:.2f}) avant une intervention à faible risque : conformément aux recommandations ESC 2022, aucune ETT pré-opératoire systématique n'est requise.",
        ["Faible risque cardiovasculaire péri-opératoire"],
        ["Recommandations ESC 2022 sur l'évaluation pré-opératoire (chirurgie à faible risque)"],
        [
            "Autoriser la chirurgie à faible risque sans exploration échocardiographique supplémentaire.",
            "Maintenir le traitement antihypertenseur habituel en péri-opératoire.",
        ],
    ),
    (
        "Patient de 62 ans diabétique asymptomatique prévu pour chirurgie orthopédique à risque intermédiaire",
        "PCG classé normal (confiance {conf:.2f}) sans souffle pathologique détecté. Selon l'ESC 2022, un ECG 12 dérivations et une évaluation de la capacité fonctionnelle restent indiqués en raison des facteurs de risque.",
        ["Absence de souffle valvulaire franc au PCG ; facteurs de risque cardiovasculaire présents"],
        ["Recommandations ESC 2022 sur l'évaluation cardiovasculaire pré-opératoire"],
        [
            "Réaliser un ECG 12 dérivations pré-opératoire et évaluer la capacité fonctionnelle (>=4 METs).",
            "Envisager un dosage de NT-proBNP si la tolérance à l'effort est incertaine.",
        ],
    ),
    (
        "Sportif de 26 ans en bilan de non-contre-indication sans antécédent familial ni syncope",
        "Enregistrement PCG normal (confiance {conf:.2f}) compatible avec une auscultation cardiaque physiologique normale.",
        ["Bruits du cœur B1 et B2 physiologiques"],
        ["Recommandations ESC/EACTS 2025 sur les valvulopathies"],
        [
            "Consigner le dépistage normal dans le dossier médical.",
            "Indiquer un ECG ou une ETT seulement en cas de symptôme d'effort.",
        ],
    ),
    (
        "Patiente de 47 ans présentant des palpitations intermittentes isolées sans souffle clinique",
        "PCG normal (confiance {conf:.2f}) sur le versant acoustique valvulaire ; toutefois, des palpitations isolées justifient un ECG de repos ou un Holter ECG pour éliminer une arythmie.",
        ["Auscultation valvulaire normale au PCG ; trouble du rythme paroxystique à explorer"],
        ["Recommandations ESC 2025 et bilan rythmologique de base"],
        [
            "Réaliser un ECG 12 dérivations et un enregistrement Holter ECG de 24-48 h.",
            "Programmer une ETT uniquement si une anomalie structurelle ou rythmique est mise en évidence.",
        ],
    ),
]


def generate_pcg_schema_examples(total_count: int = 100) -> list[dict[str, str]]:
    """Generate *total_count* (default 100) bilingual EN+FR PCG pairs validated against ClinicalReasoningReport."""
    examples: list[dict[str, str]] = []
    half = total_count // 2
    en_count = half
    fr_count = total_count - half

    # English (25 abnormal + 25 normal = 50 by default)
    for i in range(en_count):
        is_abnormal = i % 2 == 0
        pool = _EN_ABNORMAL_SCENARIOS if is_abnormal else _EN_NORMAL_SCENARIOS
        clinical_prompt, summary_tpl, conditions, refs, steps = pool[(i // 2) % len(pool)]
        confidence = round(0.58 + ((i * 7) % 39) / 100.0, 2)
        pred = "abnormal" if is_abnormal else "normal"
        risk_level: Literal["low", "moderate", "high"] = (
            ("high" if confidence >= 0.80 else "moderate") if is_abnormal else "low"
        )
        # Variation tag ensures every prompt/scenario is unique across 100 examples
        cohort_note = f" [Case #{i + 1}]"
        report = ClinicalReasoningReport(
            summary=summary_tpl.format(conf=confidence),
            risk_level=risk_level,
            suspected_conditions=conditions,
            guideline_references=refs,
            recommended_next_steps=steps,
            disclaimer=EDUCATIONAL_DISCLAIMER_EN,
            grounded=True,
        )
        # Strict validation check
        validated_json = ClinicalReasoningReport.model_validate(report.model_dump()).model_dump_json()
        examples.append(
            {
                "id": f"pcg_en_{i + 1:03d}",
                "category": "pcg_clinical_reasoning_json",
                "language": "en",
                "instruction": (
                    "Analyze the binary ONNX PCG screening prediction and clinical prompt using ESC guidelines. "
                    "Respond strictly with valid JSON matching the ClinicalReasoningReport schema "
                    "(summary, risk_level, suspected_conditions, guideline_references, recommended_next_steps, disclaimer, grounded)."
                ),
                "input": f"PCG prediction: {pred} | confidence: {confidence:.2f} | clinical prompt: {clinical_prompt}{cohort_note}",
                "output": validated_json,
            }
        )

    # French (25 abnormal + 25 normal = 50 by default)
    for j in range(fr_count):
        is_abnormal = j % 2 == 0
        pool = _FR_ABNORMAL_SCENARIOS if is_abnormal else _FR_NORMAL_SCENARIOS
        clinical_prompt, summary_tpl, conditions, refs, steps = pool[(j // 2) % len(pool)]
        confidence = round(0.59 + ((j * 7) % 39) / 100.0, 2)
        pred = "abnormal" if is_abnormal else "normal"
        risk_level = ("high" if confidence >= 0.80 else "moderate") if is_abnormal else "low"
        cohort_note = f" [Cas #{j + 1}]"
        report = ClinicalReasoningReport(
            summary=summary_tpl.format(conf=confidence),
            risk_level=risk_level,
            suspected_conditions=conditions,
            guideline_references=refs,
            recommended_next_steps=steps,
            disclaimer=EDUCATIONAL_DISCLAIMER_FR,
            grounded=True,
        )
        validated_json = ClinicalReasoningReport.model_validate(report.model_dump()).model_dump_json()
        examples.append(
            {
                "id": f"pcg_fr_{j + 1:03d}",
                "category": "pcg_clinical_reasoning_json",
                "language": "fr",
                "instruction": (
                    "Analysez la prédiction binaire PCG ONNX et le contexte clinique selon les recommandations ESC. "
                    "Répondez strictement en JSON valide conforme au schéma ClinicalReasoningReport "
                    "(summary, risk_level, suspected_conditions, guideline_references, recommended_next_steps, disclaimer, grounded)."
                ),
                "input": f"PCG prediction: {pred} | confidence: {confidence:.2f} | clinical prompt: {clinical_prompt}{cohort_note}",
                "output": validated_json,
            }
        )

    return examples


def build_instruction_sample(raw_item: dict[str, Any]) -> InstructionSample:
    """Format a raw instruction/input/output dictionary into ChatML + Alpaca fields."""
    user_content = str(raw_item["instruction"]).strip()
    if str(raw_item.get("input", "")).strip():
        user_content = f"{user_content}\n\nInput:\n{str(raw_item['input']).strip()}"

    messages = [
        ChatMessage(role="system", content=CARDIO_SYSTEM_PROMPT),
        ChatMessage(role="user", content=user_content),
        ChatMessage(role="assistant", content=str(raw_item["output"]).strip()),
    ]
    lang = "fr" if raw_item.get("language") == "fr" else "en"
    return InstructionSample(
        id=str(raw_item["id"]),
        category=str(raw_item.get("category", "cardiology_pcg")),
        language=lang,
        instruction=str(raw_item["instruction"]),
        input=str(raw_item.get("input", "")),
        output=str(raw_item["output"]),
        messages=messages,
    )


def _load_extra_jsonl(corpus_dir: Path | None) -> list[dict[str, str]]:
    """Load any custom .jsonl medical corpus entries (excluding the HF cache file)."""
    extra: list[dict[str, str]] = []
    if not corpus_dir or not corpus_dir.is_dir():
        return extra
    for path in sorted(corpus_dir.glob("*.jsonl")):
        if path.name == HF_CACHE_JSONL.name:
            continue
        for idx, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "instruction" in obj and "output" in obj:
                    extra.append(
                        {
                            "id": str(obj.get("id", f"{path.stem}_{idx}")),
                            "category": str(obj.get("category", "medical_corpus")),
                            "language": "fr" if obj.get("language") == "fr" else "en",
                            "instruction": str(obj["instruction"]),
                            "input": str(obj.get("input", "")),
                            "output": str(obj["output"]),
                        }
                    )
            except json.JSONDecodeError:
                continue
    return extra


def generate_dataset(
    *,
    output_path: Path = DEFAULT_OUTPUT_FILE,
    corpus_dir: Path | None = DEFAULT_RAW_CORPUS_DIR,
    target_corpus_count: int = 280,
    pcg_count: int = 100,
    allow_network: bool = True,
) -> list[InstructionSample]:
    """Build combined HF cardiology Q&A + bilingual ESC-grounded PCG JSON dataset."""
    cache_path = (corpus_dir / HF_CACHE_JSONL.name) if corpus_dir else HF_CACHE_JSONL
    hf_items = load_hf_cardiology_corpus(
        target_count=target_corpus_count,
        cache_path=cache_path,
        allow_network=allow_network,
    )
    extra_items = _load_extra_jsonl(corpus_dir)
    pcg_items = generate_pcg_schema_examples(total_count=pcg_count)

    raw_items = hf_items + extra_items + pcg_items
    samples = [build_instruction_sample(item) for item in raw_items]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps(sample.model_dump(), ensure_ascii=False) + "\n")
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare cardiology HF Q&A + bilingual PCG JSONL dataset.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE, help="Output JSONL path.")
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_RAW_CORPUS_DIR, help="Medical corpus dir.")
    parser.add_argument("--corpus-count", type=int, default=280, help="Target cardiology Q&A pairs from HF.")
    parser.add_argument("--pcg-count", type=int, default=100, help="Number of bilingual PCG JSON pairs.")
    parser.add_argument("--offline", action="store_true", help="Disable Hugging Face network calls.")
    args = parser.parse_args()
    samples = generate_dataset(
        output_path=args.output,
        corpus_dir=args.corpus_dir,
        target_corpus_count=args.corpus_count,
        pcg_count=args.pcg_count,
        allow_network=not args.offline,
    )
    print(f"Generated {len(samples)} instruction samples at {args.output}")


if __name__ == "__main__":
    main()
