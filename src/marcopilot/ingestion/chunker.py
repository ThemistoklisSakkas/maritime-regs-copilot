"""Structure-aware chunking.

Rules:
1. A chunk never crosses a unit boundary (an Article, a CFR section, an ISM section...).
2. A unit that fits the token budget becomes exactly one chunk.
3. A longer unit is packed paragraph by paragraph; a paragraph that alone exceeds the budget is
   split at line breaks, then sentences, then (last resort) word windows.
4. Every chunk carries its heading path and unit label, so a fragment is always citable as
   "Article 10(2)" even when it was cut out of a long article.
5. Consecutive chunks of the same unit overlap by a few sentences, so a sentence that depends
   on the one before it is not stranded without context.
"""

from __future__ import annotations

from dataclasses import dataclass

from marcopilot.config import ChunkingConfig
from marcopilot.ingestion.text import count_tokens, split_sentences
from marcopilot.models import Chunk, ParsedDocument, Unit

OVERLAP_MARKER = "[...]"


@dataclass(frozen=True)
class _Piece:
    label: str | None
    text: str
    page: int | None
    tokens: int


def chunk_document(doc: ParsedDocument, config: ChunkingConfig) -> list[Chunk]:
    chunks: list[Chunk] = []
    for unit in doc.units:
        chunks += chunk_unit(doc, unit, config)
    return chunks


def chunk_unit(doc: ParsedDocument, unit: Unit, config: ChunkingConfig) -> list[Chunk]:
    groups = _pack(list(_pieces(unit, config.max_tokens)), config)
    return [
        _make_chunk(doc, unit, index, pieces, overlap)
        for index, (overlap, pieces) in enumerate(groups)
    ]


def _pieces(unit: Unit, max_tokens: int):
    for paragraph in unit.paragraphs:
        tokens = count_tokens(paragraph.text)
        if tokens <= max_tokens:
            yield _Piece(paragraph.label, paragraph.text, paragraph.page, tokens)
            continue
        for part in split_long_text(paragraph.text, max_tokens):
            yield _Piece(paragraph.label, part, paragraph.page, count_tokens(part))


def split_long_text(text: str, max_tokens: int) -> list[str]:
    """Split an oversized paragraph into parts of at most max_tokens, at the most natural seams."""
    segments: list[str] = []
    for line in text.split("\n"):
        if count_tokens(line) <= max_tokens:
            segments.append(line)
            continue
        for sentence in split_sentences(line):
            if count_tokens(sentence) <= max_tokens:
                segments.append(sentence)
            else:
                segments += _word_windows(sentence, max_tokens)
    parts: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for segment in segments:
        tokens = count_tokens(segment)
        if current and current_tokens + tokens > max_tokens:
            parts.append("\n".join(current))
            current, current_tokens = [], 0
        current.append(segment)
        current_tokens += tokens
    if current:
        parts.append("\n".join(current))
    return parts


def _word_windows(text: str, max_tokens: int) -> list[str]:
    words = text.split()
    windows, current = [], []
    for word in words:
        if current and count_tokens(" ".join([*current, word])) > max_tokens:
            windows.append(" ".join(current))
            current = []
        current.append(word)
    if current:
        windows.append(" ".join(current))
    return windows


def _pack(pieces: list[_Piece], config: ChunkingConfig) -> list[tuple[str, list[_Piece]]]:
    """Greedy packing into groups of at most max_tokens; returns (overlap_text, pieces) pairs."""
    groups: list[tuple[str, list[_Piece]]] = []
    overlap, current, used = "", [], 0
    for piece in pieces:
        if current and used + piece.tokens > config.max_tokens:
            groups.append((overlap, current))
            overlap = tail_text(current[-1].text, config.overlap_tokens)
            used = count_tokens(f"{OVERLAP_MARKER} {overlap}") if overlap else 0
            if used + piece.tokens > config.max_tokens:
                overlap, used = "", 0
            current = []
        current.append(piece)
        used += piece.tokens
    if current:
        groups.append((overlap, current))
    return groups


def tail_text(text: str, budget: int) -> str:
    """The last whole sentences of text that fit in budget tokens ("" if none fits)."""
    if budget <= 0:
        return ""
    kept: list[str] = []
    used = 0
    for sentence in reversed(split_sentences(text.replace("\n", " "))):
        tokens = count_tokens(sentence)
        if used + tokens > budget:
            break
        kept.insert(0, sentence)
        used += tokens
    return " ".join(kept)


def _make_chunk(
    doc: ParsedDocument, unit: Unit, index: int, pieces: list[_Piece], overlap: str
) -> Chunk:
    body = "\n".join(p.text for p in pieces)
    text = f"{OVERLAP_MARKER} {overlap}\n{body}" if overlap else body
    labels: list[str] = []
    for piece in pieces:
        if piece.label and piece.label not in labels:
            labels.append(piece.label)
    pages = [p.page for p in pieces if p.page is not None]
    return Chunk(
        chunk_id=f"{doc.meta.doc_id}::{unit.unit_id}::{index:02d}",
        doc_id=doc.meta.doc_id,
        unit_id=unit.unit_id,
        unit_kind=unit.kind,
        unit_label=unit.label,
        unit_title=unit.title,
        heading_path=unit.path,
        para_labels=labels,
        text=text,
        n_tokens=count_tokens(text),
        page_start=min(pages) if pages else None,
        page_end=max(pages) if pages else None,
        amended_by=unit.amended_by,
        meta=doc.meta,
    )
