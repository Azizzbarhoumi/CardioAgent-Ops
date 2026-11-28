"""Table-safe chunking strategies for clinical guideline documents."""

from __future__ import annotations

from dataclasses import dataclass, field

from rag_engine.ingestion.loader import RawDocument


@dataclass
class DocumentChunk:
    """A single chunk ready for embedding and vector indexing."""

    chunk_id: str
    doc_id: str
    source: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and "|" in stripped[1:]


def _split_blocks_preserving_tables(text: str) -> list[tuple[bool, str]]:
    """Split text into [(is_table, block_text), ...] keeping Markdown tables contiguous."""
    lines = text.splitlines()
    blocks: list[tuple[bool, str]] = []
    buffer: list[str] = []
    in_table = False

    for line in lines:
        line_is_table = _is_table_line(line)
        if line_is_table != in_table and buffer:
            block_str = "\n".join(buffer).strip()
            if block_str:
                blocks.append((in_table, block_str))
            buffer = []
        in_table = line_is_table
        buffer.append(line)

    if buffer:
        block_str = "\n".join(buffer).strip()
        if block_str:
            blocks.append((in_table, block_str))
    return blocks


def _split_prose(text: str, *, chunk_size: int, chunk_overlap: int) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    length = len(cleaned)
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            split_at = max(cleaned.rfind("\n", start, end), cleaned.rfind(". ", start, end))
            if split_at > start + chunk_size // 3:
                end = split_at + 1
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= length:
            break
        start = max(end - chunk_overlap, start + 1)
    return chunks


def _split_oversized_table_by_rows(table_text: str, max_table_chars: int) -> list[str]:
    """Only if a single table exceeds max_table_chars, split on row boundaries repeating header."""
    rows = [r for r in table_text.splitlines() if r.strip()]
    if len(rows) <= 3 or len(table_text) <= max_table_chars:
        return [table_text]

    header_rows = rows[:2] if len(rows) >= 2 and set(rows[1].replace("|", "").replace("-", "").replace(":", "").strip()) == set() else rows[:1]
    body_rows = rows[len(header_rows) :]
    header_block = "\n".join(header_rows)

    chunks: list[str] = []
    current = list(header_rows)
    for row in body_rows:
        candidate = "\n".join(current + [row])
        if len(candidate) > max_table_chars and len(current) > len(header_rows):
            chunks.append("\n".join(current))
            current = list(header_rows) + [row]
        else:
            current.append(row)
    if len(current) > len(header_rows) or not chunks:
        chunks.append("\n".join(current) if current else header_block)
    return chunks


def chunk_text(
    text: str,
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
    max_table_chars: int = 4000,
) -> list[str]:
    """Split text into chunks while keeping Markdown tables intact (never split mid-row)."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    cleaned = text.strip()
    if not cleaned:
        return []

    blocks = _split_blocks_preserving_tables(cleaned)
    chunks: list[str] = []
    pending_prose = ""

    for is_table, block in blocks:
        if is_table:
            if len(pending_prose) + len(block) + 2 <= max(chunk_size, len(block)) and len(block) <= chunk_size:
                combined = f"{pending_prose}\n\n{block}".strip() if pending_prose else block
                if len(combined) <= chunk_size:
                    chunks.append(combined)
                    pending_prose = ""
                    continue
            if pending_prose:
                chunks.extend(_split_prose(pending_prose, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
                pending_prose = ""
            chunks.extend(_split_oversized_table_by_rows(block, max_table_chars=max(max_table_chars, chunk_size)))
        else:
            pending_prose = f"{pending_prose}\n\n{block}".strip() if pending_prose else block

    if pending_prose:
        chunks.extend(_split_prose(pending_prose, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    return chunks


def chunk_documents(
    documents: list[RawDocument],
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[DocumentChunk]:
    """Chunk a list of parsed documents into DocumentChunk objects."""
    all_chunks: list[DocumentChunk] = []
    for doc in documents:
        pieces = chunk_text(doc.content, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for idx, piece in enumerate(pieces):
            meta = {**doc.metadata, "source": doc.source, "doc_id": doc.doc_id, "chunk_index": str(idx)}
            all_chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc.doc_id}__chunk_{idx}",
                    doc_id=doc.doc_id,
                    source=doc.source,
                    text=piece,
                    metadata=meta,
                )
            )
    return all_chunks
