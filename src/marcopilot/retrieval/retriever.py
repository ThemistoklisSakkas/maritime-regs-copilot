"""The retriever: one entry point for all four retrieval modes.

bm25           lexical only
dense          embeddings only
hybrid         BM25 + dense, fused with Reciprocal Rank Fusion
hybrid_rerank  hybrid, then the top candidates are re-scored by a cross-encoder
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from marcopilot.config import AppConfig, RetrievalConfig, RetrievalMode
from marcopilot.models import Chunk
from marcopilot.retrieval.bm25 import BM25Index
from marcopilot.retrieval.dense import (
    DenseIndex,
    Embedder,
    SentenceTransformerEmbedder,
    load_or_build_vectors,
)
from marcopilot.retrieval.filters import SearchFilters, build_mask
from marcopilot.retrieval.fusion import reciprocal_rank_fusion
from marcopilot.retrieval.rerank import CrossEncoderReranker, Reranker


def index_text(chunk: Chunk) -> str:
    """Indexed text: the heading path makes "FuelEU Article 2 Scope" searchable in every chunk."""
    return f"{chunk.context_header}\n{chunk.text}"


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # meaning depends on mode: BM25, cosine, RRF or cross-encoder score
    bm25_rank: int | None = None  # 1-based position in each leg, for explaining results
    dense_rank: int | None = None


class Retriever:
    def __init__(
        self,
        chunks: list[Chunk],
        config: RetrievalConfig,
        embedder: Embedder,
        reranker: Reranker,
        cache_dir: Path,
    ) -> None:
        self.chunks = chunks
        self.config = config
        self._texts = [index_text(c) for c in chunks]
        self._bm25 = BM25Index(self._texts)
        self._embedder = embedder
        self._reranker = reranker
        self._cache_dir = cache_dir
        self._dense: DenseIndex | None = None

    def _dense_index(self) -> DenseIndex:
        if self._dense is None:  # built on first use: bm25-only runs never load the model
            vectors = load_or_build_vectors(self._texts, self._embedder, self._cache_dir)
            self._dense = DenseIndex(vectors)
        return self._dense

    def search(
        self,
        query: str,
        mode: RetrievalMode | None = None,
        filters: SearchFilters | None = None,
        top_k: int | None = None,
        lexical_query: str | None = None,
    ) -> list[Hit]:
        """Retrieve top_k chunks.

        lexical_query: an English rendering of a non-English question. It is used where the
        words themselves matter (BM25 and the cross-encoder), while the multilingual embedding
        model keeps the original wording.
        """
        mode = mode or self.config.mode
        top_k = top_k or self.config.top_k
        lexical_query = lexical_query or query
        n = self.config.candidates_per_retriever
        mask = build_mask(self.chunks, filters)
        if not mask.any():
            return []

        bm25 = self._bm25.search(lexical_query, mask, n) if mode != "dense" else []
        dense: list[tuple[int, float]] = []
        if mode != "bm25":
            query_vector = self._embedder.encode_queries([query])[0]
            dense = self._dense_index().search(query_vector, mask, n)
        bm25_rank = {i: r for r, (i, _) in enumerate(bm25, start=1)}
        dense_rank = {i: r for r, (i, _) in enumerate(dense, start=1)}

        if mode == "bm25":
            ranked = bm25
        elif mode == "dense":
            ranked = dense
        else:
            ranked = reciprocal_rank_fusion(
                [[i for i, _ in bm25], [i for i, _ in dense]], k=self.config.rrf_k
            )
            if mode == "hybrid_rerank":
                candidates = [i for i, _ in ranked[: self.config.rerank_top_n]]
                passages = [self._texts[i] for i in candidates]
                scores = self._reranker.score(lexical_query, passages)
                ranked = sorted(zip(candidates, scores, strict=True), key=lambda p: -p[1])

        return [
            Hit(self.chunks[i], score, bm25_rank.get(i), dense_rank.get(i))
            for i, score in ranked[:top_k]
        ]


def build_retriever(config: AppConfig, chunks: list[Chunk] | None = None) -> Retriever:
    from marcopilot.ingestion.pipeline import load_chunks

    retrieval = config.retrieval
    return Retriever(
        chunks=chunks if chunks is not None else load_chunks(config.paths.processed_dir),
        config=retrieval,
        embedder=SentenceTransformerEmbedder(
            retrieval.embedding_model,
            retrieval.embedding_query_prefix,
            retrieval.embedding_passage_prefix,
        ),
        reranker=CrossEncoderReranker(retrieval.reranker_model),
        cache_dir=config.paths.processed_dir,
    )
