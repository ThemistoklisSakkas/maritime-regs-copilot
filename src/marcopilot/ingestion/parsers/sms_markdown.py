"""Parser for the synthetic company SMS manual: one Markdown file per procedure.

Each file starts with YAML front matter (doc_id, revision, effective date...), because in a real
SMS every procedure is revised independently (ISM Code element 11, document control).
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from marcopilot.models import Paragraph, ParsedDocument, SourceSpec, Unit

FRONT_MATTER_RE = re.compile(r"\A---\n(?P<yaml>.*?)\n---\n", re.DOTALL)
SECTION_RE = re.compile(r"^##\s+(?P<num>\d{1,2})\s+(?P<title>.+)$")
PARAGRAPH_RE = re.compile(r"^(?P<num>\d{1,2}(?:\.\d{1,2})+)\s+")


class SmsFrontMatter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_id: str = Field(pattern=r"^SMS-[A-Z]{2,3}-\d{2}$")
    title: str
    revision: int = Field(ge=0)
    effective_date: date
    approved_by: str
    applies_to: list[str] = Field(default_factory=lambda: ["all"])


def parse_sms(spec: SourceSpec, path: Path) -> list[ParsedDocument]:
    files = sorted(path.glob("*.md")) if path.is_dir() else [path]
    return [parse_sms_file(spec, f) for f in files]


def parse_sms_file(spec: SourceSpec, path: Path) -> ParsedDocument:
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    match = FRONT_MATTER_RE.match(text)
    if not match:
        raise ValueError(f"{path.name}: missing YAML front matter")
    front = SmsFrontMatter.model_validate(yaml.safe_load(match["yaml"]))
    meta = spec.document_meta().model_copy(
        update={
            "doc_id": front.doc_id,
            "title": f"{front.doc_id} {front.title}",
            "short_name": front.doc_id,
            "version": f"Rev. {front.revision}",
            "edition": f"Rev. {front.revision}, {front.effective_date.isoformat()}",
            "effective_date": front.effective_date,
            "ship_types": front.applies_to,
        }
    )
    units, warnings = _units(text[match.end() :].splitlines(), front.doc_id)
    return ParsedDocument(meta=meta, units=units, warnings=warnings)


def _units(lines: list[str], doc_id: str) -> tuple[list[Unit], list[str]]:
    units: list[Unit] = []
    warnings: list[str] = []
    current: Unit | None = None
    label: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        if current is not None and buffer:
            current.paragraphs.append(Paragraph(label=label, text="\n".join(buffer)))
        buffer = []

    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("# "):
            continue
        section = SECTION_RE.match(line)
        if section:
            flush()
            current = Unit(
                unit_id=f"sec_{section['num']}",
                kind="procedure_section",
                label=f"§{section['num']}",
                title=section["title"].strip(),
                paragraphs=[],
            )
            units.append(current)
            label = None
            continue
        if current is None:
            warnings.append(f"{doc_id}: text before first section ignored: {line[:40]!r}")
            continue
        numbered = PARAGRAPH_RE.match(line)
        if numbered:
            flush()
            label = numbered["num"]
        buffer.append(line)
    flush()
    return [u for u in units if u.paragraphs], warnings
