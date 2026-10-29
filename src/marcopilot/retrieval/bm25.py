"""Lexical retrieval with BM25.

Strength: exact identifiers ("3gb", "164.11", "MARPOL", "BDN") and rare technical terms.
Weakness: no synonyms ("UKC" vs "under keel clearance") and no cross-language matching,
so a Greek query only matches through the Latin-script terms and numbers it contains.
"""

from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

# Keeps dotted/hyphenated identifiers together: "164.11", "4.05-1", "3gb", "mepc.352".
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
STOPWORDS = frozenset(
    {
        "a", "an", "and", "any", "are", "as", "at", "be", "been", "by", "for", "from", "has",
        "have", "if", "in", "into", "is", "it", "its", "may", "not", "of", "on", "or", "such",
        "that", "the", "their", "there", "these", "this", "those", "to", "under", "was", "were",
        "what", "when", "where", "which", "who", "will", "with", "shall", "should",
    }
)  # fmt: skip


def bm25_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, texts: list[str]) -> None:
        self._bm25 = BM25Okapi([bm25_tokens(t) for t in texts])
        self.size = len(texts)

    def search(self, query: str, mask: np.ndarray, n: int) -> list[tuple[int, float]]:
        """Top-n (index, score) among allowed chunks; only chunks sharing a term with the query."""
        tokens = bm25_tokens(query)
        if not tokens:
            return []
        scores = np.asarray(self._bm25.get_scores(tokens), dtype=float)
        scores[~mask] = -np.inf
        order = np.argsort(-scores)[:n]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]
