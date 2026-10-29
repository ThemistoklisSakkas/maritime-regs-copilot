"""PDF parser tests on a synthetic PDF generated at test time (no PDF is committed)."""

import pymupdf
import pytest

from marcopilot.ingestion.parsers.pdf_generic import parse_pdf

PARSER_OPTIONS = {
    "skip_pages": [1],
    "body_start": r"^1\s+GENERAL$",
    "heading_levels": [
        {
            "kind": "section",
            "pattern": r"^(?P<num>\d{1,2})\s+(?P<title>[A-Z][A-Z ,'\-]{2,})$",
            "label": "Section {num}",
        }
    ],
    "paragraph_pattern": r"^(?P<num>\d{1,2}(?:\.\d{1,2}){1,3})\.?\s+",
}

PAGES = [
    ["TEST CODE COVER PAGE"],
    ["RES 1/Test", "- 1 -", "THE ASSEMBLY,", "ADOPTS the Code."],
    [
        "RES 1/Test",
        "- 2 -",
        "1",
        "GENERAL",
        "1.1",
        "Definitions",
        "1.1.1",
        "Company means the owner of the ship.",
        "1.2 The objectives are safety",
        "and environ-",
        "mental protection.",
    ],
    [
        "RES 1/Test",
        "- 3 -",
        "5 000 tonnes is not a heading",
        "2 MASTER'S AUTHORITY",
        "2.1 The master has overriding authority.",
        "4 SKIPPED NUMBER IS NOT A HEADING",
    ],
]


@pytest.fixture
def pdf_doc(tmp_path, make_spec):
    path = tmp_path / "test.pdf"
    pdf = pymupdf.open()
    for lines in PAGES:
        page = pdf.new_page()
        for i, line in enumerate(lines):
            page.insert_text((72, 72 + 14 * i), line, fontsize=10)
    pdf.save(path)
    pdf.close()
    spec = make_spec("pdf", PARSER_OPTIONS, doc_type="imo_resolution", jurisdiction="IMO")
    [doc] = parse_pdf(spec, path)
    return doc


def test_front_matter_before_body_start(pdf_doc):
    front = pdf_doc.units[0]
    assert front.kind == "front_matter"
    assert "ADOPTS the Code." in front.paragraphs[0].text
    assert front.paragraphs[0].page == 2


def test_running_headers_and_cover_are_removed(pdf_doc):
    all_text = " ".join(p.text for u in pdf_doc.units for p in u.paragraphs)
    assert "RES 1/Test" not in all_text
    assert "- 2 -" not in all_text
    assert "COVER PAGE" not in all_text


def test_sections_paragraphs_and_pages(pdf_doc):
    section_1, section_2 = pdf_doc.units[1:]
    assert (section_1.label, section_1.title) == ("Section 1", "General")
    assert [p.label for p in section_1.paragraphs] == ["1.1", "1.1.1", "1.2"]
    assert section_1.paragraphs[1].text == "1.1.1 Company means the owner of the ship."
    assert "safety and environmental protection." in section_1.paragraphs[2].text
    # A paragraph that runs over a page break continues on the next page, unbroken.
    assert section_1.paragraphs[2].text.endswith("5 000 tonnes is not a heading")
    assert section_1.paragraphs[0].page == 3
    assert (section_2.label, section_2.title) == ("Section 2", "Master's authority")


def test_out_of_sequence_numbers_are_not_headings(pdf_doc):
    assert [u.label for u in pdf_doc.units[1:]] == ["Section 1", "Section 2"]
    section_2_text = " ".join(p.text for p in pdf_doc.units[2].paragraphs)
    assert "4 SKIPPED NUMBER IS NOT A HEADING" in section_2_text
