"""Configuration settings for the RAG pipeline."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GUIDELINES_DIR = PROJECT_ROOT / "Data" / "external" / "esc_guidelines"
DEFAULT_PERSIST_DIR = PROJECT_ROOT / "rag_engine" / ".chroma_db"
DEFAULT_MULTILINGUAL_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class RAGConfig(BaseModel):
    """Configuration for guideline ingestion, chunking, embedding, and retrieval."""

    guidelines_dir: Path = Field(default=DEFAULT_GUIDELINES_DIR)
    persist_dir: Path = Field(default=DEFAULT_PERSIST_DIR)
    collection_name: str = Field(default="esc_cardio_guidelines")
    qdrant_host: str = Field(default_factory=lambda: os.getenv("QDRANT_HOST", "localhost"))
    qdrant_port: int = Field(default_factory=lambda: int(os.getenv("QDRANT_PORT", "6333")))
    qdrant_collection: str = Field(default_factory=lambda: os.getenv("QDRANT_COLLECTION", "esc_cardio_guidelines"))
    qdrant_in_memory: bool = Field(
        default_factory=lambda: os.getenv("QDRANT_IN_MEMORY", "false").lower() in {"1", "true", "yes"}
    )
    embedding_model_name: str = Field(
        default_factory=lambda: os.getenv("RAG_EMBEDDING_MODEL", DEFAULT_MULTILINGUAL_MODEL)
    )
    embedding_model: str = Field(
        default_factory=lambda: os.getenv("RAG_EMBEDDING_MODEL", DEFAULT_MULTILINGUAL_MODEL)
    )
    chunk_size: int = Field(default=500, ge=100, le=4000)
    chunk_overlap: int = Field(default=80, ge=0, le=1000)
    top_k: int = Field(default=3, ge=1, le=20)
    score_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    use_ephemeral_store: bool = Field(
        default_factory=lambda: os.getenv("RAG_EPHEMERAL_STORE", "true").lower() in {"1", "true", "yes"}
    )
    vector_db_host: str | None = Field(default_factory=lambda: os.getenv("VECTOR_DB_HOST") or None)
    vector_db_port: int = Field(default_factory=lambda: int(os.getenv("VECTOR_DB_PORT", "8002")))
    allow_offline_embeddings: bool = Field(
        default_factory=lambda: os.getenv("RAG_OFFLINE_EMBEDDINGS", "true").lower() in {"1", "true", "yes"}
    )


rag_settings = RAGConfig()
