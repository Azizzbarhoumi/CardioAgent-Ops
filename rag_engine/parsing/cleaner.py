"""Text parsing and normalization for clinical guidelines (table-aware)."""

from __future__ import annotations

import re

from rag_engine.ingestion.loader import RawDocument


def clean_guideline_text(text: str) -> str:
    """Normalize line breaks and excess whitespace while preserving Markdown table rows."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned_lines: list[str] = []
    for line in normalized.splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            # Preserve exact Markdown table row spacing structure
            cleaned_lines.append(stripped)
        else:
            cleaned_lines.append(re.sub(r"[ \t]+", " ", line).rstrip())
    joined = "\n".join(cleaned_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def parse_documents(documents: list[RawDocument]) -> list[RawDocument]:
    """Return cleaned copies of loaded guideline documents."""
    parsed: list[RawDocument] = []
    for doc in documents:
        cleaned = clean_guideline_text(doc.content)
        if cleaned:
            parsed.append(
                RawDocument(
                    text=cleaned,
                    doc_id=doc.doc_id,
                    source=doc.source,
                    metadata=dict(doc.metadata),
                )
            )
    return parsed
