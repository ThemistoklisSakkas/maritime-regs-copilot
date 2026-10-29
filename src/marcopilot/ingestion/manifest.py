"""Load the public source manifest and the optional private (gitignored) one."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from marcopilot.config import PROJECT_ROOT, AppConfig
from marcopilot.models import FILE_EXTENSIONS, SourceSpec

PUBLIC_MANIFEST = PROJECT_ROOT / "data" / "sources.yaml"
PRIVATE_MANIFEST_NAME = "sources.local.yaml"


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sources: list[SourceSpec]


def load_manifest(path: Path) -> list[SourceSpec]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {"sources": []}
    return Manifest.model_validate(raw).sources


def load_all_sources(
    config: AppConfig, public_manifest: Path = PUBLIC_MANIFEST
) -> list[SourceSpec]:
    """Public manifest plus data/private/sources.local.yaml if it exists. Ids must be unique."""
    sources = load_manifest(public_manifest)
    private_manifest = config.paths.private_dir / PRIVATE_MANIFEST_NAME
    if private_manifest.exists():
        private = load_manifest(private_manifest)
        if any(spec.origin != "private" for spec in private):
            raise ValueError(f"every source in {private_manifest} must have origin: private")
        sources += private
    ids = [spec.id for spec in sources]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"duplicate source ids: {duplicates}")
    return sources


def local_path(spec: SourceSpec, config: AppConfig, root: Path = PROJECT_ROOT) -> Path:
    """Where the source lives on disk: fetched file, private file, or synthetic folder."""
    if spec.origin == "public":
        return config.paths.raw_dir / f"{spec.id}{FILE_EXTENSIONS[spec.format]}"
    assert spec.path is not None
    if spec.path.is_absolute():
        return spec.path
    base = config.paths.private_dir if spec.origin == "private" else root
    return base / spec.path
