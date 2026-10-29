"""Dense (semantic) retrieval with a multilingual embedding model.

Strength: meaning over wording, synonyms, and Greek questions against English text.
Weakness: weaker on exact identifiers and numbers, and every chunk must be embedded once.

At ~600 chunks an exact brute-force cosine search over a NumPy matrix takes well under a
millisecond, so no vector database is needed. At hundreds of thousands of chunks an
approximate index (Qdrant, pgvector, FAISS) would replace DenseIndex behind the same API.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def encode_queries(self, texts: list[str]) -> np.ndarray: ...

    def encode_passages(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Loads the model lazily, so commands that do not need it stay fast."""

    def __init__(self, model_name: str, query_prefix: str = "", passage_prefix: str = "") -> None:
        self.name = model_name
        self._query_prefix = query_prefix
        self._passage_prefix = passage_prefix
        self._model = None

    def _encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            from transformers.utils import logging as hf_logging

            hf_logging.disable_progress_bar()
            self._model = SentenceTransformer(self.name, device="cpu")
        vectors = self._model.encode(
            texts, batch_size=16, normalize_embeddings=True, show_progress_bar=show_progress
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode([self._query_prefix + t for t in texts])

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode([self._passage_prefix + t for t in texts], show_progress=True)


class DenseIndex:
    def __init__(self, vectors: np.ndarray) -> None:
        self.vectors = vectors  # rows are L2-normalised, so dot product = cosine similarity

    def search(self, query_vector: np.ndarray, mask: np.ndarray, n: int) -> list[tuple[int, float]]:
        scores = self.vectors @ query_vector
        scores = np.where(mask, scores, -np.inf)
        order = np.argsort(-scores)[:n]
        return [(int(i), float(scores[i])) for i in order if np.isfinite(scores[i])]


def load_or_build_vectors(texts: list[str], embedder: Embedder, cache_dir: Path) -> np.ndarray:
    """Embed passages once and cache them, keyed by model name and exact text content.

    Any change in the chunks (re-ingest, new source) or the model changes the key,
    so a stale cache can never be used by mistake.
    """
    digest = hashlib.sha256(embedder.name.encode())
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\0")
    path = cache_dir / f"embeddings_{digest.hexdigest()[:16]}.npy"
    if path.exists():
        return np.load(path)
    vectors = embedder.encode_passages(texts)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors
