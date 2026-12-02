from datetime import date

import pytest

from marcopilot.config import PROJECT_ROOT
from marcopilot.ingestion.parsers.sms_markdown import parse_sms, parse_sms_file

SMS_DIR = PROJECT_ROOT / "data" / "synthetic" / "sms_manual"

PROCEDURE = """---
doc_id: SMS-OP-99
title: Test Procedure
revision: 2
effective_date: 2026-01-01
approved_by: Tester
applies_to: [bulk_carrier]
---

# SMS-OP-99 Test Procedure

## 1 Purpose
1.1 First rule.
- bullet belonging to 1.1

## 2 Records
2.1 Keep records 3 years.
"""


@pytest.fixture
def sms_spec(make_spec):
    return make_spec(
        "sms_markdown",
        doc_type="company_sms",
        jurisdiction="company",
        origin="synthetic",
        url=None,
        path="unused",
    )


def test_front_matter_overrides_document_metadata(tmp_path, sms_spec):
    path = tmp_path / "proc.md"
    path.write_text(PROCEDURE, encoding="utf-8")
    doc = parse_sms_file(sms_spec, path)
    assert doc.meta.doc_id == "SMS-OP-99"
    assert doc.meta.version == "Rev. 2"
    assert doc.meta.edition == "Rev. 2, 2026-01-01"
    assert doc.meta.effective_date == date(2026, 1, 1)
    assert doc.meta.ship_types == ["bulk_carrier"]


def test_sections_and_numbered_paragraphs(tmp_path, sms_spec):
    path = tmp_path / "proc.md"
    path.write_text(PROCEDURE, encoding="utf-8")
    units = parse_sms_file(sms_spec, path).units
    assert [(u.label, u.title) for u in units] == [("§1", "Purpose"), ("§2", "Records")]
    assert units[0].paragraphs[0].text == "1.1 First rule.\n- bullet belonging to 1.1"


def test_missing_front_matter_is_an_error(tmp_path, sms_spec):
    path = tmp_path / "bad.md"
    path.write_text("# No front matter\n", encoding="utf-8")
    with pytest.raises(ValueError, match="front matter"):
        parse_sms_file(sms_spec, path)


def test_committed_sms_manual_parses_cleanly(sms_spec):
    docs = parse_sms(sms_spec, SMS_DIR)
    assert len(docs) >= 9
    ids = [d.meta.doc_id for d in docs]
    assert len(ids) == len(set(ids))
    for doc in docs:
        assert doc.units, doc.meta.doc_id
        assert not doc.warnings, doc.warnings
