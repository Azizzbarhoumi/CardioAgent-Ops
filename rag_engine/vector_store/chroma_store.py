"""ChromaDB vector store wrapper configured for cosine similarity."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb

from rag_engine.chunking.splitter import DocumentChunk


class ChromaVectorStore:
    """Manages a ChromaDB collection with cosine distance metric."""

    def __init__(
        self,
        *,
        collection_name: str = "esc_cardio_guidelines",
        persist_dir: Path | None = None,
        ephemeral: bool = True,
        host: str | None = None,
        port: int = 8002,
    ):
        self.collection_name = collection_name
        if host:
            self.client = chromadb.HttpClient(host=host, port=port)
        elif ephemeral or persist_dir is None:
            self.client = chromadb.EphemeralClient()
        else:
            persist_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(persist_dir))

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self.collection.count()

    def upsert_chunks(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
            embeddings=embeddings,
        )

    def query(self, query_embedding: list[float], *, top_k: int = 3) -> list[dict[str, Any]]:
        total = self.count()
        if total == 0:
            return []
        n_results = min(top_k, total)
        raw = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        dists = raw.get("distances", [[]])[0]
        ids = raw.get("ids", [[]])[0]
        results: list[dict[str, Any]] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metas, dists):
            # Chroma cosine distance = 1 - cosine_similarity; clamp to [0, 1].
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            results.append(
                {
                    "chunk_id": chunk_id,
                    "text": text,
                    "source": (meta or {}).get("source", "unknown"),
                    "section": (meta or {}).get("section", ""),
                    "score": similarity,
                    "metadata": meta or {},
                }
            )
        return results


class ChromaStore:
    """Chroma backend with the same interface as :class:`QdrantStore`.

    This is the store wired into Docker (`vector-db` service). It lets
    :class:`rag_engine.pipeline.rag_pipeline.RAGPipeline` and the
    KnowledgeRAG agent switch from Qdrant to Chroma without other changes.

    * ``host`` set  -> ``chromadb.HttpClient`` (the `vector-db` container)
    * ``host`` None -> in-process ``EphemeralClient`` (local runs / tests)
    """

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        collection_name: str | None = None,
        embedder: Any = None,
    ):
        from rag_engine.configs.settings import rag_settings
        from rag_engine.embeddings.embedder import Embedder

        self._host = host if host is not None else rag_settings.vector_db_host
        self._port = port or rag_settings.vector_db_port
        self._collection_name = collection_name or rag_settings.collection_name
        self._embedder = embedder or Embedder()
        self._client = None
        self._collection = None

    @property
    def client(self):
        if self._client is None:
            if self._host:
                self._client = chromadb.HttpClient(host=self._host, port=self._port)
            else:
                self._client = chromadb.EphemeralClient()
        return self._client

    @property
    def collection(self):
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self._collection_name, metadata={"hnsw:space": "cosine"}
            )
        return self._collection

    def create_collection(self, recreate: bool = False) -> None:
        if recreate:
            try:
                self.client.delete_collection(self._collection_name)
            except Exception:
                pass
            self._collection = None
        _ = self.collection

    def collection_exists(self) -> bool:
        try:
            return self._collection_name in {
                getattr(c, "name", c) for c in self.client.list_collections()
            }
        except Exception:
            return False

    def count(self) -> int:
        return self.collection.count()

    def upsert_chunks(self, chunks: list, batch_size: int = 64) -> int:
        import uuid

        if not chunks:
            return 0
        vectors = self._embedder.embed([c.text for c in chunks], batch_size=batch_size)
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            metadatas = []
            for c in batch:
                meta: dict[str, Any] = {"source": c.source, "chunk_index": int(c.chunk_index)}
                for k, v in (c.metadata or {}).items():
                    # Chroma metadata values must be scalars.
                    if isinstance(v, (str, int, float, bool)):
                        meta[k] = v
                metadatas.append(meta)
            self.collection.upsert(
                ids=[str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c.source}:{c.chunk_index}")) for c in batch],
                documents=[c.text for c in batch],
                metadatas=metadatas,
                embeddings=[v.tolist() for v in vectors[i : i + batch_size]],
            )
        return len(chunks)

    def search(
        self,
        query_vector: list[float],
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        from rag_engine.configs.settings import rag_settings

        k = top_k or rag_settings.top_k
        threshold = score_threshold if score_threshold is not None else rag_settings.score_threshold
        total = self.count()
        if total == 0:
            return []
        raw = self.collection.query(
            query_embeddings=[query_vector],
            n_results=min(k, total),
            include=["documents", "metadatas", "distances"],
        )
        hits: list[dict[str, Any]] = []
        for cid, text, meta, dist in zip(
            raw["ids"][0], raw["documents"][0], raw["metadatas"][0], raw["distances"][0]
        ):
            score = max(0.0, min(1.0, 1.0 - float(dist)))
            if score < threshold:
                continue
            meta = meta or {}
            hits.append(
                {
                    "id": cid,
                    "score": score,
                    "text": text,
                    "source": meta.get("source", ""),
                    "chunk_index": meta.get("chunk_index"),
                    "metadata": meta,
                }
            )
        return hits
