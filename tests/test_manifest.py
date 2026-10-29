import pytest
from pydantic import ValidationError

from marcopilot.config import load_config
from marcopilot.ingestion.manifest import (
    PUBLIC_MANIFEST,
    load_all_sources,
    load_manifest,
    local_path,
)


def test_public_manifest_is_valid_and_documented():
    sources = load_manifest(PUBLIC_MANIFEST)
    assert len({s.id for s in sources}) == len(sources)
    for spec in sources:
        assert spec.licence, spec.id
        assert spec.version or spec.origin == "synthetic", spec.id
        if spec.origin == "public":
            assert spec.effective_date is not None, spec.id


def test_no_private_source_in_public_manifest():
    assert all(s.origin != "private" for s in load_manifest(PUBLIC_MANIFEST))


def test_public_source_without_url_is_rejected(tmp_path):
    path = tmp_path / "sources.yaml"
    path.write_text(
        "sources:\n  - {id: x, title: X, short_name: X, doc_type: eu_regulation,\n"
        "     jurisdiction: EU, format: pdf, origin: public, licence: L}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="needs a url"):
        load_manifest(path)


def test_private_manifest_is_merged_and_must_be_private(tmp_path):
    config = load_config(root=tmp_path)
    config.paths.private_dir.mkdir(parents=True)
    entry = (
        "  - {{id: solas, title: SOLAS, short_name: SOLAS, doc_type: licensed,\n"
        "     jurisdiction: IMO, format: pdf, origin: {origin}, path: solas.pdf, licence: own}}\n"
    )
    private = config.paths.private_dir / "sources.local.yaml"

    private.write_text("sources:\n" + entry.format(origin="private"), encoding="utf-8")
    sources = load_all_sources(config)
    solas = next(s for s in sources if s.id == "solas")
    assert local_path(solas, config) == config.paths.private_dir / "solas.pdf"

    private.write_text("sources:\n" + entry.format(origin="synthetic"), encoding="utf-8")
    with pytest.raises(ValueError, match="origin: private"):
        load_all_sources(config)
