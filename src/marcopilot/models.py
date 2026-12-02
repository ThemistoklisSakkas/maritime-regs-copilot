"""Core data models shared by ingestion, retrieval and answering.

Flow: SourceSpec (manifest entry) -> ParsedDocument (structure tree) -> Chunk (retrievable unit).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DocType = Literal[
    "eu_regulation", "eu_directive", "us_cfr", "imo_resolution", "company_sms", "licensed"
]
Jurisdiction = Literal["EU", "US", "IMO", "company", "other"]
SourceFormat = Literal["eurlex_xhtml", "ecfr_xml", "pdf", "sms_markdown"]
Origin = Literal["public", "private", "synthetic"]

FILE_EXTENSIONS: dict[str, str] = {
    "eurlex_xhtml": ".xhtml",
    "ecfr_xml": ".xml",
    "pdf": ".pdf",
}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DocumentMeta(_Strict):
    """Provenance of one document. Copied onto every chunk so filters and citations work."""

    doc_id: str
    title: str
    short_name: str  # used in citations, e.g. "FuelEU Maritime"
    doc_type: DocType
    jurisdiction: Jurisdiction
    origin: Origin
    version: str  # human-readable version, e.g. "Consolidated text 2025-01-01"
    edition: str = ""  # short version shown in every citation, e.g. "consol. 2025-01-01"
    effective_date: date | None = None  # date the loaded text applies from
    ship_types: list[str] = Field(default_factory=lambda: ["all"])
    applicability: str = ""
    known_amendments: list[str] = Field(default_factory=list)
    notes: str = ""
    url: str | None = None
    licence: str = ""


class SourceSpec(_Strict):
    """One entry of data/sources.yaml (or the private, gitignored sources.local.yaml)."""

    id: str = Field(pattern=r"^[a-z0-9_]+$")
    title: str
    short_name: str
    doc_type: DocType
    jurisdiction: Jurisdiction
    format: SourceFormat
    origin: Origin
    url: str | None = None
    path: Path | None = None
    licence: str
    version: str = ""
    edition: str = ""
    effective_date: date | None = None
    ship_types: list[str] = Field(default_factory=lambda: ["all"])
    applicability: str = ""
    known_amendments: list[str] = Field(default_factory=list)
    notes: str = ""
    parser: dict[str, Any] = Field(default_factory=dict)  # validated by each parser

    @model_validator(mode="after")
    def _location_matches_origin(self) -> SourceSpec:
        if self.origin == "public" and not self.url:
            raise ValueError(f"public source '{self.id}' needs a url")
        if self.origin != "public" and self.path is None:
            raise ValueError(f"{self.origin} source '{self.id}' needs a path")
        return self

    def document_meta(self) -> DocumentMeta:
        return DocumentMeta(
            doc_id=self.id,
            title=self.title,
            short_name=self.short_name,
            doc_type=self.doc_type,
            jurisdiction=self.jurisdiction,
            origin=self.origin,
            version=self.version,
            edition=self.edition,
            effective_date=self.effective_date,
            ship_types=self.ship_types,
            applicability=self.applicability,
            known_amendments=self.known_amendments,
            notes=self.notes,
            url=self.url,
            licence=self.licence,
        )


class Paragraph(_Strict):
    label: str | None = None  # "1", "(a)(2)", "12.4" ... None for unnumbered text
    text: str
    page: int | None = None  # physical PDF page (1-based); None for HTML/XML/Markdown


class Unit(_Strict):
    """Smallest citable block: an Article, an Annex, a CFR section, an ISM section..."""

    unit_id: str  # stable within a document, e.g. "art_10", "164.11", "sec_12"
    kind: str  # "article", "annex", "section", "procedure_section", "front_matter"
    label: str  # how it is cited, e.g. "Article 10", "§ 164.11", "Section 12"
    title: str = ""
    path: list[str] = Field(default_factory=list)  # ancestor headings, outermost first
    paragraphs: list[Paragraph]
    amended_by: list[str] = Field(default_factory=list)
    history: str = ""  # e.g. eCFR source/amendment note


class ParsedDocument(_Strict):
    meta: DocumentMeta
    units: list[Unit]
    warnings: list[str] = Field(default_factory=list)


class Chunk(_Strict):
    chunk_id: str
    doc_id: str
    unit_id: str
    unit_kind: str
    unit_label: str
    unit_title: str
    heading_path: list[str]
    para_labels: list[str]
    text: str
    n_tokens: int
    page_start: int | None = None
    page_end: int | None = None
    amended_by: list[str] = Field(default_factory=list)
    meta: DocumentMeta

    @property
    def location(self) -> str:
        """Unit plus paragraph range, e.g. "Article 2(1)-(3)" or "§ 164.11(a)-(c)"."""
        return format_location(self.unit_label, self.para_labels)

    @property
    def pages(self) -> str:
        if self.page_start is None:
            return ""
        if self.page_end in (None, self.page_start):
            return f"p. {self.page_start}"
        return f"pp. {self.page_start}-{self.page_end}"

    @property
    def citation(self) -> str:
        """E.g. "[SMS-OP-03 (Rev. 4, 2025-09-15), §5 (5.1-5.5)]": the edition says which
        version of the document the claim rests on, so an auditor can check it at a glance."""
        source = self.meta.short_name
        if self.meta.edition:
            source = f"{source} ({self.meta.edition})"
        parts = [source, self.location]
        if self.pages:
            parts.append(self.pages)
        return "[" + ", ".join(parts) + "]"

    @property
    def context_header(self) -> str:
        """Prepended to the text for indexing, so a chunk carries its own heading path."""
        trail = " > ".join([*self.heading_path, f"{self.unit_label} {self.unit_title}".strip()])
        return f"{self.meta.short_name} | {trail}"


def format_location(unit_label: str, labels: list[str]) -> str:
    """Render a unit label with the range of paragraph labels it covers."""
    if not labels:
        return unit_label
    first, last = labels[0], labels[-1]
    if first.startswith("("):  # CFR style: § 164.11(a)-(c)
        span = first if first == last else f"{first}-{last}"
        return f"{unit_label}{span}"
    if "." in first:  # decimal clauses: Section 12 (12.1-12.6)
        span = first if first == last else f"{first}-{last}"
        return f"{unit_label} ({span})"
    # EU style paragraph numbers: Article 2(1)-(3)
    span = f"({first})" if first == last else f"({first})-({last})"
    return f"{unit_label}{span}"
