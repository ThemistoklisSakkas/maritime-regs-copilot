"""Reciprocal Rank Fusion (Cormack et al., 2009).

score(d) = sum over rankings of 1 / (k + rank(d)), rank starting at 1.

Why ranks and not scores: BM25 scores (0..~30) and cosine similarities (0..1) are on
incomparable scales, and their distributions change from query to query. RRF only uses
positions, needs no score normalisation and no tuning beyond k (60 is the standard value).
"""

from __future__ import annotations


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for position, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + position)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
