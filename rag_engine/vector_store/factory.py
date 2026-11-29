"""Pick the vector store backend.

`RAG_VECTOR_STORE=chroma` (default) -> ChromaStore (Docker `vector-db` when
VECTOR_DB_HOST is set, otherwise in-process ephemeral).
`RAG_VECTOR_STORE=qdrant` -> QdrantStore (kept as a documented alternative,
not wired in docker compose).
"""

from __future__ import annotations

import os
from typing import Any


def make_vector_store(embedder: Any = None, collection_name: str | None = None):
    backend = os.getenv("RAG_VECTOR_STORE", "chroma").strip().lower()
    if backend == "qdrant":
        from rag_engine.vector_store.qdrant_store import QdrantStore

        return QdrantStore(collection_name=collection_name, embedder=embedder)
    from rag_engine.vector_store.chroma_store import ChromaStore

    return ChromaStore(collection_name=collection_name, embedder=embedder)
