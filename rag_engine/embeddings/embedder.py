"""Multilingual dense embedding generation with Sentence-Transformers and bilingual offline fallback."""

from __future__ import annotations

import hashlib
import math
import os
import re
import unicodedata
from typing import Sequence

import numpy as np


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Bilingual clinical concept mapping so offline deterministic fallback matches EN <-> FR queries.
BILINGUAL_CONCEPT_MAP: dict[str, str] = {
    "murmur": "concept_murmur",
    "souffle": "concept_murmur",
    "souffles": "concept_murmur",
    "systolic": "concept_systolic",
    "systolique": "concept_systolic",
    "systol": "concept_systolic",
    "diastolic": "concept_diastolic",
    "diastolique": "concept_diastolic",
    "diastol": "concept_diastolic",
    "aortic": "concept_aortic",
    "aortique": "concept_aortic",
    "aorte": "concept_aortic",
    "stenosis": "concept_stenosis",
    "retrecissement": "concept_stenosis",
    "stenose": "concept_stenosis",
    "rao": "concept_stenosis",
    "regurgitation": "concept_regurgitation",
    "insuffisance": "concept_regurgitation",
    "mitral": "concept_mitral",
    "mitrale": "concept_mitral",
    "tricuspid": "concept_tricuspid",
    "tricuspide": "concept_tricuspid",
    "echocardiography": "concept_tte",
    "echocardiographie": "concept_tte",
    "echocardiogram": "concept_tte",
    "transthoracic": "concept_tte",
    "transthoracique": "concept_tte",
    "tte": "concept_tte",
    "ett": "concept_tte",
    "heart": "concept_cardiac",
    "cardiac": "concept_cardiac",
    "cardiaque": "concept_cardiac",
    "coeur": "concept_cardiac",
    "auscultation": "concept_auscultation",
    "auscultatoire": "concept_auscultation",
    "normal": "concept_normal",
    "normale": "concept_normal",
    "abnormal": "concept_abnormal",
    "anormal": "concept_abnormal",
    "anormale": "concept_abnormal",
    "pathologique": "concept_abnormal",
    "b1": "concept_s1",
    "s1": "concept_s1",
    "b2": "concept_s2",
    "s2": "concept_s2",
}


def _fold_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


class Embedder:
    """Produces L2-normalized multilingual dense embeddings for guideline chunks and queries."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        allow_offline_fallback: bool = True,
        fallback_dim: int = 384,
    ):
        self.model_name = model_name
        self.allow_offline_fallback = allow_offline_fallback
        self.fallback_dim = fallback_dim
        self._st_model = None
        self._using_fallback = False

        force_fallback = os.getenv("RAG_FORCE_HASH_EMBEDDINGS", "false").lower() in {"1", "true", "yes"}
        allow_download = os.getenv("RAG_ALLOW_MODEL_DOWNLOAD", "false").lower() in {"1", "true", "yes"}
        if not force_fallback:
            try:
                os.environ.setdefault("USE_TF", "0")
                os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
                from sentence_transformers import SentenceTransformer

                self._st_model = SentenceTransformer(
                    model_name,
                    local_files_only=not allow_download,
                )
            except Exception:
                if not allow_offline_fallback:
                    raise
                self._using_fallback = True
        else:
            self._using_fallback = True

    @property
    def using_fallback(self) -> bool:
        return self._using_fallback

    @property
    def dimension(self) -> int:
        if self._st_model is not None:
            return int(self._st_model.get_sentence_embedding_dimension())
        return self.fallback_dim

    def _hash_embed(self, text: str) -> list[float]:
        """Deterministic bilingual accent-folded hashing embedding normalized to unit length."""
        vec = [0.0] * self.fallback_dim
        folded = _fold_accents(text)
        tokens = re.findall(r"[a-z0-9]+", folded)
        if not tokens:
            vec[0] = 1.0
            return vec

        features: list[str] = list(tokens)
        features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))
        for tok in tokens:
            concept = BILINGUAL_CONCEPT_MAP.get(tok)
            if concept is None:
                for stem, mapped in BILINGUAL_CONCEPT_MAP.items():
                    if len(stem) >= 5 and tok.startswith(stem):
                        concept = mapped
                        break
            if concept:
                features.extend([concept, concept])

        for token in features:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.fallback_dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        """Embed a sequence of strings into a 2D float32 numpy array."""
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        if self._st_model is not None:
            vectors = self._st_model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True)
            return np.asarray(vectors, dtype=np.float32)
        return np.asarray([self._hash_embed(text) for text in texts], dtype=np.float32)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of strings into list[list[float]]."""
        return self.embed(texts).tolist()

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string as a 1D float32 numpy array."""
        return self.embed([query])[0]


CardioEmbedder = Embedder
