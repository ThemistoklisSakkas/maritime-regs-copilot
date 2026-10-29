"""Parser for EUR-Lex XHTML.

Handles both layouts served by the Publications Office:
- Official Journal acts (classes "oj-ti-art", "oj-normal", ...), and
- consolidated texts (classes "title-article-norm", "norm", plus amendment markers "modref").
Both mark structure with stable element ids (cpt_I, art_10, anx_II), which we rely on
instead of the visual CSS classes wherever possible.
"""

from __future__ import annotations

import re
from pathlib import Path

import lxml.html
from lxml.html import HtmlElement
from pydantic import BaseModel, ConfigDict

from marcopilot.ingestion.text import merge_label_lines, normalize_ws
from marcopilot.models import Paragraph, ParsedDocument, SourceSpec, Unit

UNIT_ID_RE = re.compile(r"^(art|anx)_[^.]+$")
DIVISION_ID_RE = re.compile(r"^(?:.*\.)?(cpt|tis|sct|prt)_([^.]+)$")
ARTICLE_LABEL_CLASS_RE = re.compile(r"\b(oj-ti-art|title-article-norm)\b")
ANNEX_LABEL_CLASS_RE = re.compile(r"\b(oj-doc-ti|title-annex-1)\b")
DIVISION_LABEL_CLASS_RE = re.compile(r"\b(oj-ti-section-1|title-division-1)\b")
DIVISION_TITLE_CLASS_RE = re.compile(r"\b(oj-ti-section-2|title-division-2)\b")
PARAGRAPH_RE = re.compile(r"^(?P<num>\d{1,3}[a-z]?)\.\s+")
CELEX_RE = re.compile(r"\b3(\d{4})([RLD])(\d{4})\b")

SKIP_CLASSES = {"modref", "arrow", "oj-note-tag"}
BLOCK_TAGS = {
    "p",
    "div",
    "table",
    "tbody",
    "thead",
    "tr",
    "li",
    "ul",
    "ol",
    "dl",
    "dt",
    "dd",
    "br",
    "hr",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "figure",
}
IMAGE_PLACEHOLDER = "[formula or image not extracted]"
DIVISION_NAMES = {"cpt": "Chapter", "sct": "Section", "tis": "Title", "prt": "Part"}
CELEX_TYPES = {"R": "Regulation (EU)", "L": "Directive (EU)", "D": "Decision (EU)"}


class EurLexOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_celex: str | None = None  # the act itself; amendment markers pointing here are ignored
    include_units: list[str] | None = None  # load only these unit ids (e.g. ETS maritime articles)


def parse_eurlex(spec: SourceSpec, path: Path) -> list[ParsedDocument]:
    options = EurLexOptions.model_validate(spec.parser)
    root = lxml.html.document_fromstring(path.read_bytes())
    units: list[Unit] = []
    warnings: list[str] = []
    for div in root.iter("div"):
        unit_id = div.get("id", "")
        if not UNIT_ID_RE.match(unit_id) or _inside_unit(div):
            continue
        if options.include_units is not None and unit_id not in options.include_units:
            continue
        unit = _parse_unit(div, unit_id, options)
        if unit.paragraphs:
            units.append(unit)
        else:
            warnings.append(f"{unit_id}: no text extracted")
    if options.include_units is not None:
        found = {u.unit_id for u in units}
        warnings += [
            f"{u}: listed in include_units but not found"
            for u in options.include_units
            if u not in found
        ]
    return [ParsedDocument(meta=spec.document_meta(), units=units, warnings=warnings)]


# --------------------------------------------------------------------------- units


def _inside_unit(div: HtmlElement) -> bool:
    return any(UNIT_ID_RE.match(a.get("id", "")) for a in div.iterancestors("div"))


def _classes(el: HtmlElement) -> str:
    return el.get("class") or ""


def _parse_unit(div: HtmlElement, unit_id: str, options: EurLexOptions) -> Unit:
    is_article = unit_id.startswith("art_")
    label_re = ARTICLE_LABEL_CLASS_RE if is_article else ANNEX_LABEL_CLASS_RE
    label_el = next((p for p in div.iter("p") if label_re.search(_classes(p))), None)
    title_el = _title_element(div, unit_id, label_el, is_article)
    excluded = {e for e in (label_el, title_el) if e is not None}

    fallback = ("Article " if is_article else "Annex ") + unit_id.split("_", 1)[1]
    label = _text(label_el) if label_el is not None else fallback
    label = re.sub(r"^ANNEX\b", "Annex", label)
    lines = merge_label_lines(_block_lines(div, excluded))
    return Unit(
        unit_id=unit_id,
        kind="article" if is_article else "annex",
        label=label,
        title=_text(title_el) if title_el is not None else "",
        path=_division_path(div),
        paragraphs=_paragraphs(lines),
        amended_by=_amendments(div, options.base_celex),
    )


def _title_element(
    div: HtmlElement, unit_id: str, label_el: HtmlElement | None, is_article: bool
) -> HtmlElement | None:
    if is_article:
        return next((d for d in div.iter("div") if d.get("id") == f"{unit_id}.tit_1"), None)
    # Annex: the first non-empty paragraph after the "ANNEX I" label is its title.
    if label_el is None:
        return None
    for sibling in label_el.itersiblings():
        if sibling.tag == "p" and _text(sibling):
            return sibling
    return None


def _paragraphs(lines: list[str]) -> list[Paragraph]:
    """Start a new paragraph at each "1.", "2a." ...; points like "(a)" stay inside it."""
    paragraphs: list[Paragraph] = []
    label: str | None = None
    buffer: list[str] = []
    for line in lines:
        match = PARAGRAPH_RE.match(line)
        if match and buffer:
            paragraphs.append(Paragraph(label=label, text="\n".join(buffer)))
            buffer = []
        if match:
            label = match["num"]
        buffer.append(line)
    if buffer:
        paragraphs.append(Paragraph(label=label, text="\n".join(buffer)))
    return paragraphs


# --------------------------------------------------------------------------- headings


def _division_path(div: HtmlElement) -> list[str]:
    path = []
    for ancestor in reversed(list(div.iterancestors("div"))):
        match = DIVISION_ID_RE.match(ancestor.get("id", ""))
        if match:
            path.append(_division_heading(ancestor, match[1], match[2]))
    return path


def _division_heading(div: HtmlElement, kind: str, number: str) -> str:
    children = [c for c in div if isinstance(c.tag, str)]
    label_el = next((c for c in children if DIVISION_LABEL_CLASS_RE.search(_classes(c))), None)
    title_el = next((c for c in children if DIVISION_TITLE_CLASS_RE.search(_classes(c))), None)
    if title_el is None:
        title_id = f"{div.get('id')}.tit_1"
        title_el = next((c for c in children if c.get("id") == title_id), None)
    label = _text(label_el) if label_el is not None else f"{DIVISION_NAMES[kind]} {number}"
    if label.isupper():
        first, _, rest = label.partition(" ")
        label = f"{first.capitalize()} {rest}".strip()
    title = _text(title_el) if title_el is not None else ""
    if title.isupper():
        title = title.capitalize()
    return f"{label} - {title}" if title else label


# --------------------------------------------------------------------------- amendments


def _amendments(div: HtmlElement, base_celex: str | None) -> list[str]:
    """Collect amending acts from consolidated-text markers ("▼M2") in and just before the unit."""
    markers = [el for el in div.iter("p") if "modref" in _classes(el)]
    previous = div.getprevious()
    while previous is not None and previous.tag == "p" and "modref" in _classes(previous):
        markers.append(previous)
        previous = previous.getprevious()
    acts = set()
    for marker in markers:
        for anchor in marker.iter("a"):
            for match in CELEX_RE.finditer(anchor.get("title", "") + " " + anchor.get("href", "")):
                if match[0] != base_celex:
                    acts.add(_celex_name(match))
    return sorted(acts)


def _celex_name(match: re.Match[str]) -> str:
    year, kind, number = match[1], match[2], int(match[3])
    return f"{CELEX_TYPES[kind]} {year}/{number}"


# --------------------------------------------------------------------------- text


def _text(el: HtmlElement) -> str:
    return normalize_ws(el.text_content())


def _skip(node: HtmlElement, excluded: set[HtmlElement]) -> bool:
    if node in excluded:
        return True
    classes = set(_classes(node).split())
    return bool(classes & SKIP_CLASSES)


def _block_lines(root: HtmlElement, excluded: set[HtmlElement]) -> list[str]:
    """Flatten an element into text lines, breaking at block elements and joining table cells."""
    parts: list[str] = []

    def walk(node: HtmlElement) -> None:
        if not isinstance(node.tag, str):  # comments, processing instructions
            parts.append(node.tail or "")
            return
        if _skip(node, excluded) or (node.tag == "div" and "eli-title" in _classes(node)):
            parts.append(node.tail or "")
            return
        block = node.tag in BLOCK_TAGS
        if block:
            parts.append("\n")
        if node.tag == "img":
            parts.append(f" {IMAGE_PLACEHOLDER} ")
        parts.append(node.text or "")
        for child in node:
            walk(child)
        if node.tag == "td":
            parts.append(" ")
        if block:
            parts.append("\n")
        parts.append(node.tail or "")

    for child in root:
        walk(child)
    lines = (normalize_ws(line) for line in "".join(parts).split("\n"))
    return [line for line in lines if line]
