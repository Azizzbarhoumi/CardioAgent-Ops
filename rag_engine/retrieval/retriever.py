"""High-level cosine similarity retriever for the RAG pipeline."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from rag_engine.configs.settings import rag_settings
from rag_engine.embeddings.embedder import Embedder
from rag_engine.vector_store.factory import make_vector_store
from rag_engine.vector_store.qdrant_store import QdrantStore  # type hints; alternative backend


_DOI = re.compile(r"doi\.org|https?://|\bdoi:", re.I)
_CITATION = re.compile(r"(?:^|\s)\d{1,4}\.\s+[A-Z][A-Za-z'\-]+\s+[A-Z]{1,3}[,.]")
_YEAR_VOL = re.compile(r"\b(?:19|20)\d{2}\s*;\s*\**\d+")


def is_bibliography(text: str) -> bool:
    """True for reference-list chunks (citations, DOIs), which carry no recommendation text."""
    signals = len(_DOI.findall(text)) + len(_CITATION.findall(text)) + len(_YEAR_VOL.findall(text))
    words = max(len(text.split()), 1)
    return signals >= 3 or (signals >= 2 and words < 120)


@dataclass(frozen=True)
class RetrievalResult:
    """A single retrieval hit with score and provenance."""

    text: str
    score: float
    source: str
    chunk_index: int | None = None
    metadata: dict | None = None


class Retriever:
    """Query-to-results retriever backed by Qdrant cosine similarity.

    Usage::

        retriever = Retriever()
        results = retriever.retrieve("What is aortic stenosis?")
        for r in results:
            print(r.score, r.source, r.text[:80])
    """

    def __init__(
        self,
        store: QdrantStore | None = None,
        embedder: Embedder | None = None,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ):
        self._embedder = embedder or Embedder()
        self._store = store or make_vector_store(embedder=self._embedder)
        self._top_k = top_k or rag_settings.top_k
        self._score_threshold = score_threshold if score_threshold is not None else rag_settings.score_threshold

    def retrieve(self, query: str) -> list[RetrievalResult]:
        """Embed *query* and return the most similar guideline chunks."""
        query_vector = self._embedder.embed_query(query).tolist()
        hits = self._store.search(
            query_vector=query_vector,
            # over-fetch, then drop bibliography chunks so top_k real passages remain
            top_k=self._top_k * 4,
            score_threshold=self._score_threshold,
        )
        hits = [h for h in hits if not is_bibliography(h["text"])][: self._top_k]
        return [
            RetrievalResult(
                text=hit["text"],
                score=hit["score"],
                source=hit["source"],
                chunk_index=hit.get("chunk_index"),
                metadata=hit.get("metadata"),
            )
            for hit in hits
        ]

    def retrieve_as_context(self, query: str, max_tokens_approx: int = 2000) -> str:
        """Retrieve and format results as a single context string for an LLM prompt.

        Concatenates chunks in score order until the approximate character
        budget (``max_tokens_approx * 4``) is reached.
        """
        results = self.retrieve(query)
        char_budget = max_tokens_approx * 4  # rough chars-per-token estimate
        parts: list[str] = []
        total = 0
        for r in results:
            entry = f"[Source: {r.source} | Score: {r.score:.3f}]\n{r.text}"
            if total + len(entry) > char_budget:
                break
            parts.append(entry)
            total += len(entry)
        return "\n\n---\n\n".join(parts) if parts else "(No relevant guidelines found.)"

