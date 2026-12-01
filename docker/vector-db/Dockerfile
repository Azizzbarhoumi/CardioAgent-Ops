# ──────────────────────────────────────────────
# Service 2: vector-db (ChromaDB server). Stores the ESC guideline embeddings.
# Data persists in the `chroma-data` volume (/data).
# Qdrant is kept in code as an alternative (rag_engine/vector_store/qdrant_store.py)
# but is not wired here; see docker/_unused/README.md.
# ──────────────────────────────────────────────
FROM chromadb/chroma:1.5.9
EXPOSE 8000
