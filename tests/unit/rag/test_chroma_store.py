"""ChromaStore (the backend wired in docker compose) behaves like QdrantStore."""

from __future__ import annotations

import os

os.environ.setdefault("RAG_FORCE_HASH_EMBEDDINGS", "true")

import pytest

pytest.importorskip("chromadb")

from rag_engine.chunking.chunker import Chunk
from rag_engine.embeddings.embedder import Embedder
from rag_engine.vector_store.chroma_store import ChromaStore
from rag_engine.vector_store.factory import make_vector_store
from rag_engine.vector_store.qdrant_store import QdrantStore


def test_chroma_store_roundtrip_returns_sources():
    store = ChromaStore(host="", collection_name="test_chroma_roundtrip", embedder=Embedder())
    store.create_collection(recreate=True)
    chunks = [
        Chunk(text="Aortic stenosis causes a systolic ejection murmur.", source="ESC 2025.pdf", chunk_index=0, metadata={"page": 3}),
        Chunk(text="Mitral regurgitation is a holosystolic murmur.", source="ESC 2022.pdf", chunk_index=1),
        Chunk(text="Atrial fibrillation anticoagulation scores.", source="ESC 2022.pdf", chunk_index=2),
    ]
    assert store.upsert_chunks(chunks) == 3
    assert store.collection_exists() and store.count() == 3
    hits = store.search(Embedder().embed_query("souffle systolique aortique").tolist(), top_k=2)
    assert hits and hits[0]["source"] == "ESC 2025.pdf"
    assert all(0.0 <= h["score"] <= 1.0 for h in hits)


def test_factory_defaults_to_chroma_and_allows_qdrant(monkeypatch):
    monkeypatch.delenv("RAG_VECTOR_STORE", raising=False)
    assert isinstance(make_vector_store(embedder=Embedder()), ChromaStore)
    monkeypatch.setenv("RAG_VECTOR_STORE", "qdrant")
    assert isinstance(make_vector_store(embedder=Embedder()), QdrantStore)
