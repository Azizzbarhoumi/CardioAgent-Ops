"""Document loader for ESC clinical guidelines (PDF, Markdown, Text) with UTF-8/accent handling."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Document:
    """Represents a loaded clinical guideline document before chunking."""

    text: str
    source: str
    doc_id: str = ""
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def content(self) -> str:
        return self.text


# Alias preserved for modules expecting RawDocument
RawDocument = Document


def _make_doc(*, doc_id: str, source: str, content: str, metadata: dict[str, str] | None = None) -> Document:
    return Document(text=content, source=source, doc_id=doc_id, metadata=metadata or {})


BUILTIN_ESC_GUIDELINES: list[Document] = [
    _make_doc(
        doc_id="esc_vhd_systolic_murmur",
        source="ESC_2021_VHD_Guidelines_Auscultation.md",
        metadata={"section": "Systolic Murmurs & Aortic Stenosis", "topic": "systolic", "language": "en"},
        content=(
            "ESC Clinical Guidelines for Valvular Heart Disease (VHD): Systolic Murmurs.\n"
            "A harsh, crescendo-decrescendo midsystolic ejection murmur best heard at the right upper "
            "sternal border (second intercostal space) with radiation to the carotid arteries is classic "
            "for aortic stenosis (AS). Severe AS often demonstrates a delayed carotid upstroke (pulsus "
            "parvus et tardus) and diminished or absent A2 component of S2.\n"
            "A holosystolic (pansystolic) blowing murmur best heard at the cardiac apex radiating to the "
            "left axilla suggests mitral regurgitation (MR). Lower left sternal border holosystolic "
            "murmurs that accentuate with inspiration (Carvallo sign) indicate tricuspid regurgitation.\n"
            "Recommended diagnostic workup: Transthoracic echocardiography (TTE) is the first-line "
            "imaging modality (Class I, Level B) to confirm valve morphology, quantify severity, and "
            "assess left ventricular ejection fraction (LVEF)."
        ),
    ),
    _make_doc(
        doc_id="esc_vhd_diastolic_murmur",
        source="ESC_2021_VHD_Guidelines_Auscultation.md",
        metadata={"section": "Diastolic Murmurs & Regurgitant Lesions", "topic": "diastolic", "language": "en"},
        content=(
            "ESC Clinical Guidelines for Valvular Heart Disease (VHD): Diastolic Murmurs.\n"
            "Diastolic murmurs are almost always pathological and warrant specialist cardiovascular "
            "evaluation. An early diastolic, high-pitched, blowing decrescendo murmur best heard along "
            "the left sternal border with the patient leaning forward in end-expiration is characteristic "
            "of aortic regurgitation (AR), often accompanied by widened pulse pressure.\n"
            "A low-pitched, mid-diastolic rumbling murmur with an opening snap best heard at the apex "
            "in the left lateral decubitus position suggests mitral stenosis (MS).\n"
            "Recommended diagnostic workup: Urgent transthoracic echocardiography (TTE) and 12-lead ECG "
            "to evaluate chamber dimensions, transmitral gradients, and pulmonary pressures."
        ),
    ),
    _make_doc(
        doc_id="esc_pcg_continuous_and_normal",
        source="ESC_PCG_Screening_Protocol.md",
        metadata={"section": "Continuous Murmurs, Extra Sounds, and Normal PCG", "topic": "pcg", "language": "en"},
        content=(
            "ESC & Pediatric/Adult Congenital Heart Disease Auscultation Protocol.\n"
            "A continuous machinery-like murmur peaking around S2 in the left infraclavicular region "
            "is typical of patent ductus arteriosus (PDA). Innocent (functional) systolic murmurs are "
            "typically soft (Grade I-II/VI), early-to-mid systolic, localized without radiation, and "
            "accompanied by normal S1 and physiological S2 splitting.\n"
            "Normal phonocardiogram (PCG) recordings exhibit crisp S1 (mitral/tricuspid closure) and S2 "
            "(aortic/pulmonary closure) heart sounds with silent systolic and diastolic intervals and "
            "no pathological S3/S4 gallop in adults over 40 years.\n"
            "Clinical Guardrail: Automated PCG screening is an adjunct decision-support signal only "
            "and must be confirmed by clinical examination and transthoracic echocardiography."
        ),
    ),
]


def _normalize_pdf_text(text: str) -> str:
    """Normalize UTF-8 Unicode (NFC), repair hyphenated line wraps, and preserve French accents."""
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"([A-Za-zÀ-ÖØ-öø-ÿ])-\n([A-Za-zÀ-ÖØ-öø-ÿ])", r"\1\2", normalized)
    return normalized


def _infer_doc_language(text: str) -> str:
    sample = text[:2000].lower()
    fr_markers = ("cardiaque", "auscultation", "souffle", "médecine", "systolique", "diastolique", "l’", "é", "è", "à")
    return "fr" if sum(1 for m in fr_markers if m in sample) >= 2 else "en"


def _extract_pdf_text(file_path: Path) -> str:
    """Extract Markdown text (preserving tables & figures) via pymupdf4llm with pypdf fallback."""
    from rag_engine.parsing.pdf_parser import parse_pdf_to_markdown

    return parse_pdf_to_markdown(file_path, include_figures=True)


def load_documents(guidelines_dir: Path | None = None) -> list[Document]:
    """Load markdown/text/PDF guideline files, falling back to built-in ESC excerpts."""
    documents: list[Document] = []
    if guidelines_dir and guidelines_dir.is_dir():
        for file_path in sorted(guidelines_dir.rglob("*")):
            if not file_path.is_file() or file_path.name.startswith("."):
                continue
            suffix = file_path.suffix.lower()
            text = ""
            if suffix in {".txt", ".md"}:
                text = unicodedata.normalize("NFC", file_path.read_text(encoding="utf-8", errors="ignore"))
            elif suffix == ".pdf":
                text = _extract_pdf_text(file_path)
            if text.strip():
                documents.append(
                    _make_doc(
                        doc_id=file_path.stem,
                        source=file_path.name,
                        content=text,
                        metadata={
                            "path": str(file_path),
                            "language": _infer_doc_language(text),
                        },
                    )
                )
    if not documents:
        return list(BUILTIN_ESC_GUIDELINES)
    return documents


# Alias for backward compatibility
load_guideline_documents = load_documents
