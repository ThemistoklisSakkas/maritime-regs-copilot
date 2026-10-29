"""EUR-Lex parser tests on tiny synthetic documents mimicking both XHTML layouts."""

import pytest

from marcopilot.ingestion.parsers.eurlex_html import IMAGE_PLACEHOLDER, parse_eurlex

OJ_LAYOUT = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml"><body>
<div class="eli-subdivision" id="enc_1">
  <div id="cpt_I">
    <p class="oj-ti-section-1"><span class="oj-bold">Chapter I</span></p>
    <div class="eli-title" id="cpt_I.tit_1"><p class="oj-ti-section-2">General provisions</p></div>
    <div class="eli-subdivision" id="art_1">
      <p class="oj-ti-art">Article 1</p>
      <div class="eli-title" id="art_1.tit_1"><p class="oj-sti-art">Scope</p></div>
      <div id="001.001">
        <p class="oj-normal">1.   This test act applies to ships above 5 000 GT in respect of:</p>
        <table><tbody><tr><td><p class="oj-normal">(a)</p></td>
          <td><p class="oj-normal">energy used at berth<span
            class="oj-super oj-note-tag">(1)</span>;</p></td></tr></tbody></table>
      </div>
      <div id="001.002"><p class="oj-normal">2.   Member States may grant exemptions.</p></div>
    </div>
  </div>
</div>
<div class="eli-container" id="anx_I">
  <p class="oj-doc-ti">ANNEX I</p>
  <p class="oj-doc-ti">Calculation method</p>
  <p class="oj-normal">Apply Equation (1):</p>
  <p><img src="data:image/jpg;base64,AAAA"/></p>
</div>
</body></html>"""

CONSOLIDATED_LAYOUT = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml"><body>
<div class="eli-subdivision" id="enc_1">
  <div id="cpt_II">
    <p class="title-division-1">CHAPTER II</p>
    <p class="title-division-2"><span class="boldface">MONITORING</span></p>
    <p class="modref"><a href="http://publications.europa.eu/resource/celex/32023R0957"
       title="32023R0957: REPLACED">▼M2</a></p>
    <div class="eli-subdivision" id="art_4">
      <p class="title-article-norm">Article 4</p>
      <div class="eli-title" id="art_4.tit_1"><p class="stitle-article-norm">Principles</p></div>
      <div class="norm"><span class="no-parag">1.  </span>
        <div class="norm inline-element">Companies shall monitor emissions.</div></div>
      <p class="modref"><a href="http://publications.europa.eu/resource/celex/32015R0757"
         title="32015R0757">▼B</a></p>
      <div class="norm"><span class="no-parag">1a.  </span>
        <div class="norm inline-element">From 2025 also smaller ships.</div></div>
    </div>
    <div class="eli-subdivision" id="art_5">
      <p class="title-article-norm">Article 5</p>
      <p class="norm">Unamended text.</p>
    </div>
  </div>
</div>
</body></html>"""


@pytest.fixture
def parse(tmp_path, make_spec):
    def _parse(html: str, **parser_options):
        path = tmp_path / "doc.xhtml"
        path.write_text(html, encoding="utf-8")
        [doc] = parse_eurlex(make_spec("eurlex_xhtml", parser_options), path)
        return doc

    return _parse


def test_oj_layout_articles_paths_and_paragraphs(parse):
    doc = parse(OJ_LAYOUT)
    article = doc.units[0]
    assert (article.unit_id, article.label, article.title) == ("art_1", "Article 1", "Scope")
    assert article.path == ["Chapter I - General provisions"]
    assert [p.label for p in article.paragraphs] == ["1", "2"]
    # The "(a)" table cell is joined with its text and the footnote marker is dropped.
    assert "(a) energy used at berth;" in article.paragraphs[0].text


def test_annex_label_title_and_image_placeholder(parse):
    annex = parse(OJ_LAYOUT).units[1]
    assert (annex.kind, annex.label, annex.title) == ("annex", "Annex I", "Calculation method")
    assert IMAGE_PLACEHOLDER in annex.paragraphs[0].text
    assert "Calculation method" not in annex.paragraphs[0].text


def test_consolidated_layout_labels_and_tidy_headings(parse):
    article = parse(CONSOLIDATED_LAYOUT, base_celex="32015R0757").units[0]
    assert article.path == ["Chapter II - Monitoring"]
    assert [p.label for p in article.paragraphs] == ["1", "1a"]
    assert article.paragraphs[0].text == "1. Companies shall monitor emissions."
    assert "▼" not in " ".join(p.text for p in article.paragraphs)


def test_amendment_markers_become_amended_by(parse):
    article_4, article_5 = parse(CONSOLIDATED_LAYOUT, base_celex="32015R0757").units
    assert article_4.amended_by == ["Regulation (EU) 2023/957"]
    assert article_5.amended_by == []


def test_include_units_filters_and_reports_missing(parse):
    doc = parse(CONSOLIDATED_LAYOUT, include_units=["art_5", "art_99"])
    assert [u.unit_id for u in doc.units] == ["art_5"]
    assert any("art_99" in w for w in doc.warnings)


def test_unknown_parser_option_is_rejected(parse):
    with pytest.raises(ValueError):
        parse(OJ_LAYOUT, include_unit=["art_1"])
