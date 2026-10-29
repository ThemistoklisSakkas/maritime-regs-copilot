"""eCFR parser tests on a tiny synthetic part."""

from marcopilot.ingestion.parsers.ecfr_xml import parse_ecfr

ECFR_XML = """<?xml version="1.0"?>
<DIV5 N="999" TYPE="PART">
<HEAD>PART 999—TEST SAFETY RULES</HEAD>
<DIV6 N="A" TYPE="SUBPART">
<HEAD>Subpart A—General</HEAD>
<DIV8 N="999.1" TYPE="SECTION">
<HEAD>§ 999.1 Watchkeeping.</HEAD>
<P>(a) The wheelhouse is manned by persons who:</P>
<P>(1) Direct the vessel; and</P>
<P>(2) Fix its position.</P>
<P>(h) Eighth item.</P>
<P>(i) Ninth item, a letter not a numeral.</P>
<P>(1) Sub item under (i).</P>
<P>(i) Roman numeral under (1).</P>
<NOTE><HED>Note:</HED><P>Buoys alone are not used.</P></NOTE>
<CITA>[CGD 00-000, 1 FR 1, Jan. 1, 2000, as amended by USCG-2020-0001, 85 FR 1]</CITA>
</DIV8>
<DIV8 N="999.2" TYPE="SECTION">
<HEAD>§§ 999.2-999.3 [Reserved]</HEAD>
</DIV8>
</DIV6>
</DIV5>"""


def _parse(tmp_path, make_spec):
    path = tmp_path / "part.xml"
    path.write_text(ECFR_XML, encoding="utf-8")
    [doc] = parse_ecfr(make_spec("ecfr_xml", doc_type="us_cfr", jurisdiction="US"), path)
    return doc


def test_section_label_title_and_path(tmp_path, make_spec):
    doc = _parse(tmp_path, make_spec)
    assert len(doc.units) == 1  # the [Reserved] section is skipped
    section = doc.units[0]
    assert (section.label, section.title) == ("§ 999.1", "Watchkeeping")
    assert section.path == ["PART 999—TEST SAFETY RULES", "Subpart A—General"]


def test_nested_paragraph_labels(tmp_path, make_spec):
    labels = [p.label for p in _parse(tmp_path, make_spec).units[0].paragraphs]
    assert labels == ["(a)", "(a)(1)", "(a)(2)", "(h)", "(i)", "(i)(1)", "(i)(1)(i)", None]


def test_amendment_history_is_kept_out_of_text(tmp_path, make_spec):
    section = _parse(tmp_path, make_spec).units[0]
    assert "as amended by USCG-2020-0001" in section.history
    assert all("CGD 00-000" not in p.text for p in section.paragraphs)
