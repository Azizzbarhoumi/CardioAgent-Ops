"""Table-safe recursive text chunker for ESC clinical guideline documents."""

from __future__ import annotations

from dataclasses import dataclass

from rag_engine.chunking.splitter import chunk_text
from rag_engine.configs.settings import rag_settings
from rag_engine.ingestion.loader import Document


@dataclass(frozen=True)
class Chunk:
    """A text chunk with provenance metadata."""

    text: str
    source: str
    chunk_index: int
    metadata: dict | None = None


def chunk_document(
    document: Document,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    """Split a single *document* into table-safe overlapping chunks."""
    size = chunk_size or rag_settings.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else rag_settings.chunk_overlap

    if overlap >= size:
        raise ValueError(f"chunk_overlap ({overlap}) must be less than chunk_size ({size})")

    pieces = chunk_text(document.text, chunk_size=size, chunk_overlap=overlap)
    return [
        Chunk(
            text=segment,
            source=document.source,
            chunk_index=idx,
            metadata={
                **(document.metadata or {}),
                "chunk_size": size,
                "chunk_overlap": overlap,
            },
        )
        for idx, segment in enumerate(pieces)
    ]


def chunk_documents(
    documents: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    """Chunk multiple documents, returning a flat list."""
    all_chunks: list[Chunk] = []
    for doc in documents:
        all_chunks.extend(chunk_document(doc, chunk_size, chunk_overlap))
    return all_chunks
