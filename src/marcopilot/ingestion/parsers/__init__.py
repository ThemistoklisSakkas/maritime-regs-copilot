"""One parser per source format. Every parser returns ParsedDocument objects with the same shape."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from marcopilot.ingestion.parsers.ecfr_xml import parse_ecfr
from marcopilot.ingestion.parsers.eurlex_html import parse_eurlex
from marcopilot.ingestion.parsers.pdf_generic import parse_pdf
from marcopilot.ingestion.parsers.sms_markdown import parse_sms
from marcopilot.models import ParsedDocument, SourceSpec

Parser = Callable[[SourceSpec, Path], list[ParsedDocument]]

PARSERS: dict[str, Parser] = {
    "eurlex_xhtml": parse_eurlex,
    "ecfr_xml": parse_ecfr,
    "pdf": parse_pdf,
    "sms_markdown": parse_sms,
}
