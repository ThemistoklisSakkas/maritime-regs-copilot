"""Presentation helpers for the app: plain functions over data, so they can be unit tested."""

from __future__ import annotations

import html
import re
from collections import defaultdict

from marcopilot.answering.answer import normalise
from marcopilot.extraction.checks import Flag
from marcopilot.models import Chunk

SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}


def library_rows(chunks: list[Chunk]) -> list[dict]:
    """One row per loaded document, for the library table."""
    grouped: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        grouped[chunk.doc_id].append(chunk)
    rows = []
    for doc_chunks in grouped.values():
        meta = doc_chunks[0].meta
        amended = sorted({act for c in doc_chunks for act in c.amended_by})
        rows.append(
            {
                "Document": meta.short_name,
                "Title": meta.title,
                "Jurisdiction": meta.jurisdiction,
                "Origin": meta.origin,
                "Version": meta.version,
                "Applies from": meta.effective_date.isoformat() if meta.effective_date else "",
                "Units": len({c.unit_id for c in doc_chunks}),
                "Chunks": len(doc_chunks),
                "Amended by": ", ".join(amended),
                "Later amendments not loaded": ", ".join(meta.known_amendments),
                "Licence": meta.licence,
            }
        )
    return sorted(rows, key=lambda r: (r["Jurisdiction"], r["Document"]))


def document_units(chunks: list[Chunk], doc_short_name: str) -> dict[str, list[Chunk]]:
    """Chunks of a document grouped by unit, in document order, keyed by a readable label."""
    units: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        if chunk.meta.short_name != doc_short_name:
            continue
        label = f"{chunk.unit_label} {chunk.unit_title}".strip()
        units.setdefault(label, []).append(chunk)
    return units


def highlight_quote(passage: str, quote: str) -> str:
    """Escape a passage for HTML and mark the quoted sentence, if it can be located.

    The quote check is insensitive to case, whitespace and quote style, so the search maps
    back from a normalised form to the original text.
    """
    words = [re.escape(w) for w in normalise(quote).split()]
    if not words:
        return html.escape(passage)
    pattern = r"\s+".join(words).replace("'", "['‘’]").replace('"', '["“”]')
    match = re.search(pattern, passage, flags=re.IGNORECASE)
    if match is None:
        return html.escape(passage)
    before, found, after = passage[: match.start()], match[0], passage[match.end() :]
    return f"{html.escape(before)}<mark>{html.escape(found)}</mark>{html.escape(after)}"


def sorted_flags(flags: list[Flag]) -> list[Flag]:
    return sorted(flags, key=lambda f: SEVERITY_ORDER[f.severity])
