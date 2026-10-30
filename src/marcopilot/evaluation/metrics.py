"""Per-question scoring. Pure functions over results, so they are cheap to test.

Matching rules:
- unit level: a chunk matches when its "<doc_id>::<unit_id>" equals an expected unit;
- paragraph level: additionally one of the chunk's paragraph labels must be an expected label
  or a sub-label of it ("(a)" covers "(a)(2)", "1.1" covers "1.1.2"). EU labels match exactly
  ("1" must not match "1a" or "10").
"""

from __future__ import annotations

from marcopilot.evaluation.golden import Evidence, GoldenQuestion
from marcopilot.models import Chunk


def label_matches(expected: str, label: str) -> bool:
    if label == expected:
        return True
    if expected.startswith("("):  # CFR: (a) covers (a)(1)(i)
        return label.startswith(expected)
    if "." in expected or "." in label:  # decimal clauses: 1.1 covers 1.1.2
        return label.startswith(expected + ".")
    return False


def chunk_matches(chunk: Chunk, evidence: list[Evidence], paragraph_level: bool) -> bool:
    for item in evidence:
        if f"{chunk.doc_id}::{chunk.unit_id}" != item.unit:
            continue
        if not paragraph_level or item.paras is None:
            return True
        if any(label_matches(p, label) for p in item.paras for label in chunk.para_labels):
            return True
    return False


def first_match_rank(chunks: list[Chunk], evidence: list[Evidence], paragraph_level: bool):
    for rank, chunk in enumerate(chunks, start=1):
        if chunk_matches(chunk, evidence, paragraph_level):
            return rank
    return None


def key_fact_recall(question: GoldenQuestion, answer_text: str) -> float | None:
    """Share of key facts present in the answer (any accepted spelling); None if none defined."""
    if not question.key_facts:
        return None
    text = answer_text.lower()
    found = sum(
        any(alt.strip().lower() in text for alt in fact.split("|")) for fact in question.key_facts
    )
    return found / len(question.key_facts)


FLAG_MARKERS = {
    "amendment": "has been amended by",
    "not_loaded": "are not loaded",
    "company": "is a company procedure",
}


def flags_present(question: GoldenQuestion, metadata_caveats: list[str]) -> bool | None:
    if not question.flags:
        return None
    joined = " ".join(metadata_caveats)
    return all(FLAG_MARKERS[flag] in joined for flag in question.flags)
