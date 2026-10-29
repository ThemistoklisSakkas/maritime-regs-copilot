"""Re-ranking with a cross-encoder.

The embedding model encodes question and passage separately (fast, can be precomputed).
A cross-encoder reads them together and scores relevance word-against-word: much more
accurate, but it must run for every (question, passage) pair at query time. So it is used
only on the few best candidates that BM25 + dense retrieval already found.
"""

from __future__ import annotations

from typing import Protocol


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str, max_length: int = 512) -> None:
        self.name = model_name
        self._max_length = max_length
        self._model = None

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder
            from transformers.utils import logging as hf_logging

            hf_logging.disable_progress_bar()
            self._model = CrossEncoder(self.name, device="cpu", max_length=self._max_length)
        scores = self._model.predict([(query, p) for p in passages], batch_size=8)
        return [float(s) for s in scores]
