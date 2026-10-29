from typing import Any

import pytest

from marcopilot.models import SourceSpec


@pytest.fixture
def make_spec():
    def _make(fmt: str, parser: dict[str, Any] | None = None, **overrides: Any) -> SourceSpec:
        fields: dict[str, Any] = {
            "id": "test_src",
            "title": "Test source",
            "short_name": "TEST",
            "doc_type": "eu_regulation",
            "jurisdiction": "EU",
            "format": fmt,
            "origin": "public",
            "url": "https://example.test/doc",
            "licence": "test",
            "parser": parser or {},
        }
        fields.update(overrides)
        return SourceSpec(**fields)

    return _make
