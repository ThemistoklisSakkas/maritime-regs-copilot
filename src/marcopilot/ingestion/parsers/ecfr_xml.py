"""Parser for eCFR point-in-time XML (www.ecfr.gov versioner API).

Structure: DIV5 = Part, DIV6 = Subpart, DIV7 = subject group, DIV8 = Section (the citable unit),
DIV9 = Appendix. Paragraph labels follow the CFR convention (a) > (1) > (i) > (A).
"""

from __future__ import annotations

import re
from pathlib import Path

from lxml import etree
from pydantic import BaseModel, ConfigDict

from marcopilot.ingestion.text import normalize_ws
from marcopilot.models import Paragraph, ParsedDocument, SourceSpec, Unit

SECTION_HEAD_RE = re.compile(r"^§+\s*(?P<num>[\d.]+[a-z]?(?:-\d+)?)\s+(?P<title>.*?)\.?$")
LEADING_LABELS_RE = re.compile(r"^\s*((?:\([a-zA-Z0-9]{1,5}\)\s*)+)")
LABEL_TOKEN_RE = re.compile(r"\(([a-zA-Z0-9]{1,5})\)")
PATH_TAGS = {"DIV5", "DIV6", "DIV7"}
SKIP_TAGS = {"HEAD", "CITA", "SECAUTH", "EDNOTE", "AUTH", "SOURCE"}

# Parser hardened against XML entity tricks: no external entities, no network.
_XML_PARSER = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=True)


class EcfrOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")


def parse_ecfr(spec: SourceSpec, path: Path) -> list[ParsedDocument]:
    EcfrOptions.model_validate(spec.parser)
    root = etree.fromstring(path.read_bytes(), _XML_PARSER)
    units: list[Unit] = []
    warnings: list[str] = []
    for div in root.iter("DIV8", "DIV9"):
        head = normalize_ws("".join(div.findtext("HEAD") or ""))
        if "[Reserved]" in head:
            continue
        unit = _section(div, head) if div.tag == "DIV8" else _appendix(div, head)
        if unit is None:
            warnings.append(f"unrecognised heading: {head!r}")
        elif unit.paragraphs:
            units.append(unit)
        else:
            warnings.append(f"{unit.unit_id}: no text extracted")
    return [ParsedDocument(meta=spec.document_meta(), units=units, warnings=warnings)]


def _section(div: etree._Element, head: str) -> Unit | None:
    match = SECTION_HEAD_RE.match(head)
    if not match:
        return None
    return Unit(
        unit_id=match["num"],
        kind="section",
        label=f"§ {match['num']}",
        title=match["title"],
        path=_path(div),
        paragraphs=_paragraphs(div),
        history=normalize_ws(" ".join(c.xpath("string()") for c in div.iter("CITA"))),
    )


def _appendix(div: etree._Element, head: str) -> Unit:
    label, _, title = head.partition("—")  # em dash: "Appendix A to Part 151—Title"
    return Unit(
        unit_id="app_" + re.sub(r"\W+", "_", label.strip()).strip("_").lower(),
        kind="appendix",
        label=label.strip(),
        title=title.strip(),
        path=_path(div),
        paragraphs=_paragraphs(div),
    )


def _path(div: etree._Element) -> list[str]:
    heads = [
        normalize_ws(a.findtext("HEAD") or "") for a in div.iterancestors() if a.tag in PATH_TAGS
    ]
    return [h for h in reversed(heads) if h]


def _paragraphs(div: etree._Element) -> list[Paragraph]:
    paragraphs = []
    labels = _LabelTracker()
    for child in div:
        if not isinstance(child.tag, str) or child.tag in SKIP_TAGS:
            continue
        text = _table_text(child) if child.tag in {"GPOTABLE", "TABLE"} else _flat(child)
        if not text:
            continue
        label = labels.update(text) if child.tag == "P" else None
        paragraphs.append(Paragraph(label=label, text=text))
    return paragraphs


def _flat(el: etree._Element) -> str:
    return normalize_ws("".join(el.itertext()))


def _table_text(el: etree._Element) -> str:
    rows = []
    for row in el.iter("ROW", "TR", "BOXHD"):
        cells = [_flat(c) for c in row if isinstance(c.tag, str)]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


class _LabelTracker:
    """Turns successive "(a)", "(1)", "(i)" prefixes into full labels like "(a)(1)(i)"."""

    def __init__(self) -> None:
        self.stack: dict[int, str] = {}

    def update(self, text: str) -> str | None:
        match = LEADING_LABELS_RE.match(text)
        if not match:
            return None
        level = 0
        for token in LABEL_TOKEN_RE.findall(match[1]):
            level = self._level(token)
            self.stack[level] = token
            for deeper in [k for k in self.stack if k > level]:
                del self.stack[deeper]
        return "".join(f"({self.stack[k]})" for k in sorted(self.stack) if k <= level)

    def _level(self, token: str) -> int:
        if token.isdigit():
            return 2
        if token.isupper():
            return 4
        if re.fullmatch(r"[ivxl]+", token):
            # "(i)" right after "(h)" is a letter; otherwise it is a roman numeral.
            previous_letter = self.stack.get(1, "")
            if len(token) == 1 and previous_letter and ord(token) == ord(previous_letter) + 1:
                return 1
            return 3
        return 1
