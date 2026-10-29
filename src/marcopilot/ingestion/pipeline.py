"""Ingestion pipeline: manifest -> parse -> chunk -> data/processed/chunks.jsonl + report."""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path

from marcopilot.config import AppConfig
from marcopilot.ingestion.chunker import chunk_document
from marcopilot.ingestion.manifest import load_all_sources, local_path
from marcopilot.ingestion.parsers import PARSERS
from marcopilot.models import Chunk, SourceSpec

CHUNKS_FILE = "chunks.jsonl"
REPORT_FILE = "ingest_report.json"


@dataclass
class DocStats:
    doc_id: str
    source_id: str
    origin: str
    units: int
    chunks: int
    tokens_min: int
    tokens_median: int
    tokens_max: int
    with_pages: int
    warnings: list[str] = field(default_factory=list)


@dataclass
class IngestReport:
    documents: list[DocStats] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)  # sources not fetched / not found
    total_chunks: int = 0


def ingest_source(spec: SourceSpec, config: AppConfig) -> tuple[list[Chunk], list[DocStats]]:
    path = local_path(spec, config)
    chunks: list[Chunk] = []
    stats: list[DocStats] = []
    for doc in PARSERS[spec.format](spec, path):
        doc_chunks = chunk_document(doc, config.chunking)
        tokens = [c.n_tokens for c in doc_chunks] or [0]
        stats.append(
            DocStats(
                doc_id=doc.meta.doc_id,
                source_id=spec.id,
                origin=spec.origin,
                units=len(doc.units),
                chunks=len(doc_chunks),
                tokens_min=min(tokens),
                tokens_median=int(statistics.median(tokens)),
                tokens_max=max(tokens),
                with_pages=sum(c.page_start is not None for c in doc_chunks),
                warnings=doc.warnings,
            )
        )
        chunks += doc_chunks
    return chunks, stats


def run_ingest(config: AppConfig, sources: list[SourceSpec] | None = None) -> IngestReport:
    sources = sources if sources is not None else load_all_sources(config)
    report = IngestReport()
    all_chunks: list[Chunk] = []
    for spec in sources:
        if not local_path(spec, config).exists():
            report.missing.append(spec.id)
            continue
        chunks, stats = ingest_source(spec, config)
        all_chunks += chunks
        report.documents += stats
    report.total_chunks = len(all_chunks)

    out_dir = config.paths.processed_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / CHUNKS_FILE).open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(chunk.model_dump_json() + "\n")
    (out_dir / REPORT_FILE).write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return report


def load_chunks(processed_dir: Path) -> list[Chunk]:
    path = processed_dir / CHUNKS_FILE
    with path.open(encoding="utf-8") as f:
        return [Chunk.model_validate_json(line) for line in f if line.strip()]
