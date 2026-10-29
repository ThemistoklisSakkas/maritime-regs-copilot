"""Configurable parser for PDFs with numbered structure (IMO resolutions, licensed conventions).

PDFs have no structural markup, so structure is recovered from text patterns given per source
in the manifest: heading regexes per level (the last level is the citable unit) and a
paragraph-label regex. Page numbers are physical PDF pages (1-based), i.e. what a PDF viewer
jumps to, not the printed page numbers in headers/footers.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
from pydantic import BaseModel, ConfigDict, Field

from marcopilot.ingestion.text import (
    NUMBER_ONLY_RE,
    join_wrapped_lines,
    merge_label_lines,
    normalize_ws,
)
from marcopilot.models import Paragraph, ParsedDocument, SourceSpec, Unit

_DIGITS_RE = re.compile(r"\d+")


class HeadingLevel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: str
    pattern: str  # must define a "num" group; optional "title" group
    label: str = "{kind} {num}"
    sequential: bool = True  # numeric headings must count 1, 2, 3... (rejects stray numbers)


class PdfOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    skip_pages: list[int] = Field(default_factory=list)  # 1-based, e.g. cover pages
    body_start: str | None = None  # regex of the first body line; text before it is front matter
    heading_levels: list[HeadingLevel] = Field(min_length=1)
    paragraph_pattern: str | None = None  # must define a "num" group
    strip_patterns: list[str] = Field(default_factory=list)
    repeated_line_ratio: float = Field(default=0.5, gt=0, le=1)


@dataclass
class _OpenParagraph:
    label: str | None
    page: int
    lines: list[str] = field(default_factory=list)


@dataclass
class _OpenUnit:
    unit_id: str
    kind: str
    label: str
    title: str
    path: list[str]
    paragraphs: list[Paragraph] = field(default_factory=list)


def parse_pdf(spec: SourceSpec, path: Path) -> list[ParsedDocument]:
    options = PdfOptions.model_validate(spec.parser)
    with pymupdf.open(path) as pdf:
        pages = [
            (number, [normalize_ws(line) for line in page.get_text().splitlines()])
            for number, page in enumerate(pdf, start=1)
            if number not in options.skip_pages
        ]
    lines = clean_lines(pages, options)
    units, warnings = build_units(lines, options)
    return [ParsedDocument(meta=spec.document_meta(), units=units, warnings=warnings)]


def clean_lines(pages: list[tuple[int, list[str]]], options: PdfOptions) -> list[tuple[int, str]]:
    """Drop running headers/footers and join number-only lines with the text after them."""
    noise = _repeated_lines(pages, options.repeated_line_ratio)
    strip = [re.compile(p) for p in options.strip_patterns]
    result: list[tuple[int, str]] = []
    for number, page_lines in pages:
        kept = [
            line
            for line in page_lines
            if line
            and (len(line) > 1 or line.isdigit())  # lone OCR specks such as "I" or "~"
            and _DIGITS_RE.sub("#", line) not in noise
            and not any(p.search(line) for p in strip)
        ]
        result += [(number, line) for line in merge_label_lines(kept, NUMBER_ONLY_RE)]
    return result


def _repeated_lines(pages: list[tuple[int, list[str]]], ratio: float) -> set[str]:
    """Lines (digits masked) that appear on most pages are headers/footers, e.g. "- # -"."""
    if len(pages) < 3:
        return set()
    counts: Counter[str] = Counter()
    for _, page_lines in pages:
        counts.update(
            {
                _DIGITS_RE.sub("#", line)
                for line in page_lines
                if line and not NUMBER_ONLY_RE.match(line)
            }
        )
    threshold = max(2, ratio * len(pages))
    return {line for line, count in counts.items() if count >= threshold}


def build_units(lines: list[tuple[int, str]], options: PdfOptions) -> tuple[list[Unit], list[str]]:
    warnings: list[str] = []
    levels = [(lvl, re.compile(lvl.pattern)) for lvl in options.heading_levels]
    unit_level = len(levels) - 1
    paragraph_re = re.compile(options.paragraph_pattern) if options.paragraph_pattern else None

    start = 0
    if options.body_start:
        body_re = re.compile(options.body_start)
        start = next((i for i, (_, line) in enumerate(lines) if body_re.match(line)), -1)
        if start == -1:
            warnings.append(f"body_start {options.body_start!r} not found; no front matter split")
            start = 0
    units = _front_matter(lines[:start])

    path: dict[int, str] = {}
    last_number: dict[int, int] = {}
    unit: _OpenUnit | None = None
    paragraph: _OpenParagraph | None = None

    def close_paragraph() -> None:
        nonlocal paragraph
        if paragraph and unit:
            unit.paragraphs.append(
                Paragraph(
                    label=paragraph.label,
                    text=join_wrapped_lines(paragraph.lines),
                    page=paragraph.page,
                )
            )
        paragraph = None

    def close_unit() -> None:
        nonlocal unit
        close_paragraph()
        if unit and unit.paragraphs:
            units.append(Unit(**unit.__dict__))
        unit = None

    for page, line in lines[start:]:
        heading = _match_heading(line, levels, last_number)
        if heading is not None:
            depth, level, match = heading
            for deeper in [k for k in last_number if k > depth]:
                del last_number[deeper]
                path.pop(deeper, None)
            if match["num"].isdigit():
                last_number[depth] = int(match["num"])
            title = normalize_ws(match.groupdict().get("title") or "")
            label = level.label.format(num=match["num"], kind=level.kind.capitalize(), title=title)
            if depth < unit_level:
                close_unit()
                path[depth] = f"{label} - {title}" if title else label
                continue
            close_unit()
            unit = _OpenUnit(
                unit_id=f"{level.kind}_{match['num']}",
                kind=level.kind,
                label=label,
                title=title.capitalize() if title.isupper() else title,
                path=[path[k] for k in sorted(path)],
            )
            continue
        if unit is None:  # text between body_start and the first unit heading
            unit = _OpenUnit("front_body", "front_matter", "Introductory text", "", [])
        label_match = paragraph_re.match(line) if paragraph_re else None
        if label_match or paragraph is None:
            close_paragraph()
            paragraph = _OpenParagraph(label_match["num"] if label_match else None, page)
        paragraph.lines.append(line)
    close_unit()
    return units, warnings


def _match_heading(
    line: str, levels: list[tuple[HeadingLevel, re.Pattern[str]]], last_number: dict[int, int]
) -> tuple[int, HeadingLevel, re.Match[str]] | None:
    for depth, (level, pattern) in enumerate(levels):
        match = pattern.match(line)
        if not match:
            continue
        number = match["num"]
        if level.sequential and number.isdigit():
            expected = last_number.get(depth, 0) + 1
            if int(number) != expected:
                continue
        return depth, level, match
    return None


def _front_matter(lines: list[tuple[int, str]]) -> list[Unit]:
    """Resolution preamble/operative text, kept one paragraph per page so pages stay citable."""
    if not lines:
        return []
    by_page: dict[int, list[str]] = {}
    for page, line in lines:
        by_page.setdefault(page, []).append(line)
    paragraphs = [
        Paragraph(text=join_wrapped_lines(page_lines), page=page)
        for page, page_lines in by_page.items()
    ]
    return [
        Unit(unit_id="front", kind="front_matter", label="Resolution text", paragraphs=paragraphs)
    ]
