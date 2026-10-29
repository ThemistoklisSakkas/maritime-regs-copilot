"""Retrieval tests with deterministic fake models: no downloads, runs in milliseconds."""

import re
from datetime import date

import numpy as np
import pytest

from marcopilot.config import RetrievalConfig
from marcopilot.models import Chunk, DocumentMeta
from marcopilot.retrieval.bm25 import BM25Index, bm25_tokens
from marcopilot.retrieval.dense import load_or_build_vectors
from marcopilot.retrieval.devcheck import first_correct_rank, load_dev_queries
from marcopilot.retrieval.filters import SearchFilters, build_mask, ship_type_matches
from marcopilot.retrieval.fusion import reciprocal_rank_fusion
from marcopilot.retrieval.retriever import Retriever

# Tiny "embedding": a word's vector component is shared by its English and Greek forms,
# so the fake model is cross-lingual for these words, like a real multilingual model.
CONCEPTS = {
    "clearance": 0,
    "καρίνα": 0,
    "keel": 0,
    "sample": 1,
    "δείγμα": 1,
    "allowances": 2,
    "δικαιώματα": 2,
    "surrender": 2,
    "oxygen": 3,
    "οξυγόνο": 3,
}


class FakeEmbedder:
    name = "fake-embedder"

    def __init__(self) -> None:
        self.passage_calls = 0

    def _vec(self, text: str) -> np.ndarray:
        v = np.full(len(set(CONCEPTS.values())) + 1, 0.01, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            if word in CONCEPTS:
                v[CONCEPTS[word]] += 1.0
        return v / np.linalg.norm(v)

    def encode_queries(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def encode_passages(self, texts):
        self.passage_calls += 1
        return np.stack([self._vec(t) for t in texts])


class ReverseReranker:
    """Prefers the candidate the fusion step ranked last, to prove reranking reorders."""

    name = "reverse"

    def score(self, query, passages):
        return [float(i) for i in range(len(passages))]


def _chunk(doc_id, unit_id, text, ship_types=("all",), effective=None, jurisdiction="company"):
    meta = DocumentMeta(
        doc_id=doc_id,
        title=doc_id,
        short_name=doc_id,
        doc_type="company_sms",
        jurisdiction=jurisdiction,
        origin="synthetic",
        version="1",
        effective_date=effective,
        ship_types=list(ship_types),
    )
    return Chunk(
        chunk_id=f"{doc_id}::{unit_id}::00",
        doc_id=doc_id,
        unit_id=unit_id,
        unit_kind="section",
        unit_label=unit_id,
        unit_title="",
        heading_path=[],
        para_labels=[],
        text=text,
        n_tokens=len(text.split()),
        meta=meta,
    )


CHUNKS = [
    _chunk("NAV", "ukc", "Minimum under keel clearance is 10% of draft.", ["bulk_carrier"]),
    _chunk("BUNK", "samples", "The MARPOL sample is kept 12 months.", ["product_tanker"]),
    _chunk(
        "ETS",
        "art_3gb",
        "Shipping companies surrender allowances: 40 % for 2024.",
        ["cargo", "passenger"],
        date(2024, 3, 1),
        "EU",
    ),
    _chunk("HSE", "entry", "Oxygen must read 20.8% before entry.", ["all"], date(2027, 1, 1)),
]


@pytest.fixture
def retriever(tmp_path):
    config = RetrievalConfig(candidates_per_retriever=4, rerank_top_n=4, top_k=3)
    return Retriever(CHUNKS, config, FakeEmbedder(), ReverseReranker(), tmp_path)


# ------------------------------------------------------------------ BM25


def test_bm25_tokens_keep_regulation_identifiers():
    assert bm25_tokens("See Article 3gb and § 164.11, 46 CFR 4.05-1.") == [
        "see",
        "article",
        "3gb",
        "164.11",
        "46",
        "cfr",
        "4.05-1",
    ]


def test_bm25_ranks_exact_term_and_respects_mask():
    index = BM25Index([c.text for c in CHUNKS])
    all_allowed = np.ones(len(CHUNKS), dtype=bool)
    assert index.search("MARPOL sample", all_allowed, 3)[0][0] == 1
    blocked = all_allowed.copy()
    blocked[1] = False
    assert all(i != 1 for i, _ in index.search("MARPOL sample", blocked, 3))


def test_bm25_returns_nothing_for_greek_only_query():
    index = BM25Index([c.text for c in CHUNKS])
    assert index.search("ελάχιστο περιθώριο κάτω από την καρίνα", np.ones(4, dtype=bool), 3) == []


# ------------------------------------------------------------------ fusion


def test_rrf_rewards_agreement_between_rankings():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]], k=60)
    assert [item for item, _ in fused][:2] == [1, 3]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


# ------------------------------------------------------------------ filters


def test_ship_type_hierarchy():
    assert ship_type_matches("bulk_carrier", ["cargo"])
    assert ship_type_matches("product_tanker", ["all"])
    assert not ship_type_matches("bulk_carrier", ["passenger"])


def test_as_of_excludes_texts_not_yet_applicable():
    mask = build_mask(CHUNKS, SearchFilters(as_of=date(2026, 1, 1)))
    assert mask.tolist() == [True, True, True, False]


# ------------------------------------------------------------------ retriever


def test_dense_finds_greek_query_that_bm25_cannot(retriever):
    query = "ελάχιστο περιθώριο κάτω από την καρίνα"
    assert retriever.search(query, mode="bm25") == []
    assert retriever.search(query, mode="dense")[0].chunk.unit_id == "ukc"


def test_hybrid_reports_leg_ranks(retriever):
    top = retriever.search("surrender allowances 2024", mode="hybrid")[0]
    assert top.chunk.unit_id == "art_3gb"
    assert top.bm25_rank == 1 and top.dense_rank == 1


def test_rerank_reorders_fused_candidates(retriever):
    fused = [h.chunk.unit_id for h in retriever.search("oxygen sample", mode="hybrid", top_k=4)]
    reranked = [h.chunk.unit_id for h in retriever.search("oxygen sample", top_k=4)]
    assert reranked == list(reversed(fused))


def test_filters_apply_to_every_mode(retriever):
    filters = SearchFilters(jurisdictions=["EU"])
    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        hits = retriever.search("surrender allowances", mode=mode, filters=filters)
        assert {h.chunk.doc_id for h in hits} == {"ETS"}


def test_impossible_filter_returns_no_hits(retriever):
    assert retriever.search("anything", filters=SearchFilters(doc_ids=["NOPE"])) == []


# ------------------------------------------------------------------ embedding cache


def test_embedding_cache_is_reused_and_invalidated_by_content(tmp_path):
    embedder = FakeEmbedder()
    texts = [c.text for c in CHUNKS]
    first = load_or_build_vectors(texts, embedder, tmp_path)
    again = load_or_build_vectors(texts, embedder, tmp_path)
    assert embedder.passage_calls == 1 and np.array_equal(first, again)
    load_or_build_vectors([*texts[:-1], "changed text"], embedder, tmp_path)
    assert embedder.passage_calls == 2


# ------------------------------------------------------------------ dev set


def test_dev_queries_are_valid_and_reference_real_units():
    from marcopilot.config import load_config
    from marcopilot.ingestion.pipeline import CHUNKS_FILE, load_chunks

    queries = load_dev_queries()
    assert len({q.id for q in queries}) == len(queries)
    processed = load_config().paths.processed_dir
    if not (processed / CHUNKS_FILE).exists():
        pytest.skip("run `marcopilot ingest` first")
    units = {f"{c.doc_id}::{c.unit_id}" for c in load_chunks(processed)}
    missing = [e for q in queries for e in q.expected if e not in units]
    assert missing == []


def test_first_correct_rank(retriever):
    hits = retriever.search("surrender allowances 2024", mode="bm25")
    assert first_correct_rank(hits, ["ETS::art_3gb"]) == 1
    assert first_correct_rank(hits, ["NOPE::x"]) is None
