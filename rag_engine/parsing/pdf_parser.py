"""PDF parser using pymupdf4llm (page_chunks=True) for Markdown tables with pypdf fallback."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from rag_engine.parsing.figure_parser import figures_by_page_markdown


def normalize_markdown_pdf_text(text: str) -> str:
    """Normalize UTF-8 Unicode (NFC), preserve Markdown tables, and repair broken line wraps."""
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"([A-Za-zÀ-ÖØ-öø-ÿ])-\n([A-Za-zÀ-ÖØ-öø-ÿ])", r"\1\2", normalized)
    return normalized


def _extract_with_pymupdf4llm(pdf_path: Path, *, include_figures: bool = True) -> str:
    import pymupdf4llm

    page_chunks = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)
    fig_map = figures_by_page_markdown(pdf_path) if include_figures else {}

    pages_md: list[str] = []
    for idx, chunk in enumerate(page_chunks, start=1):
        meta = chunk.get("metadata") or {}
        page_num = int(meta.get("page", idx - 1)) + 1 if "page" in meta else idx
        page_text = (chunk.get("text") or "").strip()
        if page_num in fig_map:
            page_text = f"{page_text}\n\n{fig_map[page_num]}".strip()
        if page_text:
            pages_md.append(page_text)
    return normalize_markdown_pdf_text("\n\n".join(pages_md))


def _extract_with_fitz_tables(pdf_path: Path, *, include_figures: bool = True) -> str:
    """Fallback using PyMuPDF find_tables() + text extraction."""
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz

    fig_map = figures_by_page_markdown(pdf_path) if include_figures else {}
    pages_md: list[str] = []
    with fitz.open(str(pdf_path)) as doc:
        for idx, page in enumerate(doc, start=1):
            parts: list[str] = []
            text = (page.get_text("text") or "").strip()
            if text:
                parts.append(text)
            try:
                finder = page.find_tables()
                for tbl in finder.tables:
                    md_table = tbl.to_markdown()
                    if md_table and md_table.strip():
                        parts.append(md_table.strip())
            except Exception:
                pass
            if idx in fig_map:
                parts.append(fig_map[idx])
            if parts:
                pages_md.append("\n\n".join(parts))
    return normalize_markdown_pdf_text("\n\n".join(pages_md))


def _extract_with_pypdf(pdf_path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    joined = "\n\n".join((page.extract_text() or "").strip() for page in reader.pages)
    return normalize_markdown_pdf_text(joined)


def parse_pdf_to_markdown(pdf_path: Path, *, include_figures: bool = True) -> str:
    """Extract PDF to Markdown preserving tables (pymupdf4llm primary) and figures (PyMuPDF)."""
    try:
        text = _extract_with_pymupdf4llm(pdf_path, include_figures=include_figures)
        if text.strip():
            return text
    except Exception:
        pass

    try:
        text = _extract_with_fitz_tables(pdf_path, include_figures=include_figures)
        if text.strip():
            return text
    except Exception:
        pass

    try:
        return _extract_with_pypdf(pdf_path)
    except Exception:
        return ""
