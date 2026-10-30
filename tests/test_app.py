"""UI smoke tests with Streamlit's AppTest, plus the presentation helpers. No API calls."""

from datetime import date

import pytest
from streamlit.testing.v1 import AppTest

from marcopilot.config import PROJECT_ROOT, load_config
from marcopilot.extraction.checks import Flag
from marcopilot.ingestion.pipeline import CHUNKS_FILE
from marcopilot.models import Chunk, DocumentMeta
from marcopilot.presentation import (
    document_units,
    highlight_quote,
    library_rows,
    sorted_flags,
)

APP = str(PROJECT_ROOT / "app" / "streamlit_app.py")


def _chunk(doc, unit, index=0, **fields):
    meta = DocumentMeta(
        doc_id=doc,
        title=f"{doc} title",
        short_name=doc,
        doc_type="eu_regulation",
        jurisdiction="EU",
        origin="public",
        version="v1",
        effective_date=date(2025, 1, 1),
        known_amendments=fields.pop("known", []),
    )
    base = dict(
        chunk_id=f"{doc}::{unit}::{index:02d}",
        doc_id=doc,
        unit_id=unit,
        unit_kind="article",
        unit_label=f"Article {unit}",
        unit_title="Scope",
        heading_path=[],
        para_labels=[],
        text="text",
        n_tokens=10,
        meta=meta,
    )
    base.update(fields)
    return Chunk(**base)


def test_library_rows_summarise_each_document():
    chunks = [
        _chunk("A", "1", amended_by=["Reg 2"]),
        _chunk("A", "1", 1),
        _chunk("A", "2"),
        _chunk("B", "1", known=["MSC.1"]),
    ]
    a, b = library_rows(chunks)
    assert (a["Document"], a["Units"], a["Chunks"], a["Amended by"]) == ("A", 2, 3, "Reg 2")
    assert b["Later amendments not loaded"] == "MSC.1"


def test_document_units_groups_chunks_in_order():
    chunks = [_chunk("A", "1"), _chunk("A", "1", 1), _chunk("A", "2"), _chunk("B", "9")]
    units = document_units(chunks, "A")
    assert list(units) == ["Article 1 Scope", "Article 2 Scope"]
    assert len(units["Article 1 Scope"]) == 2


def test_highlight_marks_the_quote_across_case_and_line_breaks():
    passage = "1. The BDN shall\nbe kept for 3 years."
    assert highlight_quote(passage, "the bdn shall be kept") == (
        "1. <mark>The BDN shall\nbe kept</mark> for 3 years."
    )


def test_highlight_handles_typographic_quotes():
    assert "<mark>" in highlight_quote("the company’s ships", "the company's ships")


def test_highlight_escapes_html_in_source_text():
    result = highlight_quote("<script>x</script> ships", "ships")
    assert "<script>" not in result and "<mark>ships</mark>" in result
    assert "<script>" not in highlight_quote("<script>", "absent quote")


def test_flags_are_sorted_by_severity():
    flags = [Flag("A", "info", ""), Flag("B", "error", ""), Flag("C", "warning", "")]
    assert [f.rule for f in sorted_flags(flags)] == ["B", "C", "A"]


@pytest.fixture
def app():
    if not (load_config().paths.processed_dir / CHUNKS_FILE).exists():
        pytest.skip("run `marcopilot ingest` first")
    return AppTest.from_file(APP, default_timeout=60).run()


def test_app_starts_with_all_tabs_and_no_exception(app):
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Ask", "Document library", "Noon reports"]


def test_library_lists_documents(app):
    assert len(app.dataframe) >= 1
    assert "Document" in [box.label for box in app.selectbox]


def test_free_noon_check_shows_the_injected_fault(app):
    checks = [b for b in app.button if b.label.startswith("Check stored values")]
    checks[0].click().run()
    assert not app.exception
    assert any("SPEED_DISTANCE" in e.value for e in app.error)


def test_answer_with_citations_renders_without_an_api_call(app):
    from marcopilot.answering.answer import AnswerResult, VerifiedClaim
    from marcopilot.retrieval.retriever import Hit

    chunk = _chunk("MRV", "2", text="This Regulation applies to ships of 5 000 GT.")
    claim = VerifiedClaim(
        "Applies from 5 000 GT.",
        [chunk.citation],
        [chunk.chunk_id],
        "ships of 5 000 GT",
        True,
        True,
    )
    result = AnswerResult(
        "Which ships?",
        "en",
        "answered",
        claims=[claim],
        sources=[Hit(chunk, 5.0)],
        metadata_caveats=["Amended later."],
    )
    app.session_state["history"] = [("Which ships?", result)]
    app.run()
    assert not app.exception
    assert [e.label for e in app.expander] == [chunk.citation]
    assert any("<mark>ships of 5 000 GT</mark>" in m.value for m in app.markdown)
