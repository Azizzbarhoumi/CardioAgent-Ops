"""PyMuPDF figure extraction and optional Ollama VLM diagram transcription."""

from __future__ import annotations

import base64
import os
import re
from dataclasses import dataclass
from pathlib import Path

import httpx


@dataclass(frozen=True)
class ExtractedFigure:
    """Represents an embedded figure/diagram extracted from a PDF page."""

    page_number: int  # 1-based page number
    xref: int
    ext: str
    caption: str
    vlm_markdown: str | None = None

    def to_markdown(self) -> str:
        header = f"> **[Figure | Page {self.page_number}]** {self.caption}"
        if self.vlm_markdown:
            return f"{header}\n{self.vlm_markdown.strip()}"
        return header


def _vlm_enabled() -> bool:
    return os.getenv("ENABLE_VLM_PARSING", "false").strip().lower() in {"1", "true", "yes", "on"}


def _find_page_figure_caption(page_text: str, fig_index: int) -> str:
    """Extract a nearby Figure/Diagram caption from the page text, or return a safe fallback."""
    for line in page_text.splitlines():
        stripped = line.strip()
        if re.match(r"^(Figure|Fig\.?|Diagram|Schéma|Tableau|Central Illustration)\b", stripped, re.IGNORECASE):
            return stripped[:240]
    return f"Embedded clinical diagram/figure #{fig_index} (caption not explicitly matched)."


def _transcribe_with_ollama_vlm(
    image_bytes: bytes,
    *,
    caption: str,
    ollama_base_url: str,
    vlm_model: str,
    timeout_s: float = 15.0,
) -> str | None:
    """Send a figure image to Ollama's vision endpoint; return None cleanly if offline/error."""
    encoded = base64.b64encode(image_bytes).decode("ascii")
    prompt = (
        "Transcribe the clinical rules, decision arrows, thresholds, and labels in this "
        f"cardiology guideline diagram into concise Markdown bullet points. Context caption: {caption}"
    )
    payload = {
        "model": vlm_model,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [encoded],
            }
        ],
    }
    try:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.post(f"{ollama_base_url.rstrip('/')}/api/chat", json=payload)
            resp.raise_for_status()
            content = resp.json().get("message", {}).get("content", "").strip()
            return content or None
    except Exception:
        return None


def parse_pdf_figures(
    pdf_path: Path,
    *,
    enable_vlm: bool | None = None,
    ollama_base_url: str | None = None,
    vlm_model: str | None = None,
    max_figures: int = 40,
) -> list[ExtractedFigure]:
    """Extract embedded figures from *pdf_path* via PyMuPDF and optionally caption via Ollama VLM."""
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz

    use_vlm = _vlm_enabled() if enable_vlm is None else enable_vlm
    base_url = (ollama_base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
    model = vlm_model or os.getenv("OLLAMA_VLM_MODEL", "qwen2.5vl:7b")

    extracted: list[ExtractedFigure] = []
    seen_xrefs: set[int] = set()

    with fitz.open(str(pdf_path)) as doc:
        for page_idx, page in enumerate(doc):
            images = page.get_images(full=True)
            if not images:
                continue
            page_text = page.get_text("text") or ""
            for img_info in images:
                xref = int(img_info[0])
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                try:
                    img_dict = doc.extract_image(xref)
                except Exception:
                    continue
                img_bytes = img_dict.get("image") or b""
                width = int(img_dict.get("width", 0))
                height = int(img_dict.get("height", 0))
                # Skip tiny icons/logos (< 80x80 px)
                if not img_bytes or (width > 0 and height > 0 and (width < 80 or height < 80)):
                    continue

                caption = _find_page_figure_caption(page_text, len(extracted) + 1)
                vlm_md = None
                if use_vlm:
                    vlm_md = _transcribe_with_ollama_vlm(
                        img_bytes,
                        caption=caption,
                        ollama_base_url=base_url,
                        vlm_model=model,
                    )

                extracted.append(
                    ExtractedFigure(
                        page_number=page_idx + 1,
                        xref=xref,
                        ext=str(img_dict.get("ext", "png")),
                        caption=caption,
                        vlm_markdown=vlm_md,
                    )
                )
                if len(extracted) >= max_figures:
                    return extracted
    return extracted


def figures_by_page_markdown(
    pdf_path: Path,
    *,
    enable_vlm: bool | None = None,
    ollama_base_url: str | None = None,
    vlm_model: str | None = None,
) -> dict[int, str]:
    """Return a mapping of 1-based page numbers to Markdown figure blocks."""
    figures = parse_pdf_figures(
        pdf_path,
        enable_vlm=enable_vlm,
        ollama_base_url=ollama_base_url,
        vlm_model=vlm_model,
    )
    by_page: dict[int, list[str]] = {}
    for fig in figures:
        by_page.setdefault(fig.page_number, []).append(fig.to_markdown())
    return {page: "\n\n".join(blocks) for page, blocks in by_page.items()}
