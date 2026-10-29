"""Compare retrieval modes on the development query set.

Metrics per mode:
- hit@1 / hit@k: share of queries whose top-1 / top-k results contain an expected unit
- MRR: mean of 1/rank of the first correct unit (0 if not in the top k)
- latency: mean seconds per query (after models are loaded)
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from marcopilot.config import PROJECT_ROOT, RetrievalMode
from marcopilot.retrieval.retriever import Hit, Retriever

DEV_QUERIES = PROJECT_ROOT / "data" / "eval" / "dev_queries.yaml"
MODES: tuple[RetrievalMode, ...] = ("bm25", "dense", "hybrid", "hybrid_rerank")

# Maps a question to its English rendering for the lexical leg (None = use as is).
Translator = Callable[[str], str | None]


class DevQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    lang: str
    query: str
    expected: list[str] = Field(min_length=1)


class OutOfScopeQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    lang: str
    query: str


@dataclass
class ModeResult:
    mode: str
    lang: str
    n: int
    hit_at_1: float
    hit_at_k: float
    mrr: float
    latency_s: float
    misses: list[str]


@dataclass
class ScoreProfile:
    query_id: str
    in_scope: bool
    top_score: float
    correct_at_1: bool


def _raw(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_dev_queries(path: Path = DEV_QUERIES) -> list[DevQuery]:
    return [DevQuery.model_validate(q) for q in _raw(path)["queries"]]


def load_out_of_scope(path: Path = DEV_QUERIES) -> list[OutOfScopeQuery]:
    return [OutOfScopeQuery.model_validate(q) for q in _raw(path).get("out_of_scope", [])]


def first_correct_rank(hits: list[Hit], expected: list[str]) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        if f"{hit.chunk.doc_id}::{hit.chunk.unit_id}" in expected:
            return rank
    return None


def _translations(queries, translator: Translator | None) -> dict[str, str | None]:
    """Translate once up front, so translation time is not counted as retrieval latency."""
    return {q.id: translator(q.query) if translator else None for q in queries}


def evaluate(
    retriever: Retriever,
    queries: list[DevQuery],
    modes: tuple[str, ...] = MODES,
    k: int = 5,
    translator: Translator | None = None,
) -> list[ModeResult]:
    retriever.search("warm-up", mode="hybrid_rerank")  # load models outside the timing
    lexical = _translations(queries, translator)
    results = []
    for mode in modes:
        ranks: dict[str, int | None] = {}
        start = time.perf_counter()
        for q in queries:
            hits = retriever.search(q.query, mode=mode, top_k=k, lexical_query=lexical[q.id])
            ranks[q.id] = first_correct_rank(hits, q.expected)
        elapsed = (time.perf_counter() - start) / len(queries)
        for lang in ("all", *sorted({q.lang for q in queries})):
            subset = [q for q in queries if lang == "all" or q.lang == lang]
            r = [ranks[q.id] for q in subset]
            results.append(
                ModeResult(
                    mode=mode,
                    lang=lang,
                    n=len(subset),
                    hit_at_1=sum(x == 1 for x in r) / len(r),
                    hit_at_k=sum(x is not None for x in r) / len(r),
                    mrr=sum(1 / x for x in r if x) / len(r),
                    latency_s=elapsed,
                    misses=[q.id for q in subset if ranks[q.id] is None],
                )
            )
    return results


def score_profile(
    retriever: Retriever,
    in_scope: list[DevQuery],
    out_of_scope: list[OutOfScopeQuery],
    translator: Translator | None = None,
) -> list[ScoreProfile]:
    """Top cross-encoder score per query, to choose the "not found" threshold."""
    lexical = _translations([*in_scope, *out_of_scope], translator)
    profile = []
    for q in [*in_scope, *out_of_scope]:
        hits = retriever.search(q.query, mode="hybrid_rerank", top_k=1, lexical_query=lexical[q.id])
        expected = getattr(q, "expected", None)
        profile.append(
            ScoreProfile(
                query_id=q.id,
                in_scope=expected is not None,
                top_score=hits[0].score if hits else float("-inf"),
                correct_at_1=bool(expected and hits and first_correct_rank(hits, expected) == 1),
            )
        )
    return profile
