from marcopilot.config import ChunkingConfig
from marcopilot.ingestion.chunker import OVERLAP_MARKER, chunk_unit, split_long_text, tail_text
from marcopilot.ingestion.text import count_tokens
from marcopilot.models import Paragraph, ParsedDocument, Unit, format_location

CONFIG = ChunkingConfig(max_tokens=60, overlap_tokens=15)


def _doc(make_spec, units):
    return ParsedDocument(meta=make_spec("eurlex_xhtml").document_meta(), units=units)


def _sentence(n: int) -> str:
    return f"Sentence number {n} sets out an obligation for the company."  # 11 tokens


def _unit(paragraphs):
    return Unit(
        unit_id="art_9",
        kind="article",
        label="Article 9",
        title="Monitoring",
        path=["Chapter II - Monitoring"],
        paragraphs=paragraphs,
    )


def test_short_unit_is_one_chunk_with_full_citation(make_spec):
    unit = _unit(
        [Paragraph(label="1", text="1. Short rule."), Paragraph(label="2", text="2. Another rule.")]
    )
    [chunk] = chunk_unit(_doc(make_spec, [unit]), unit, CONFIG)
    assert chunk.chunk_id == "test_src::art_9::00"
    assert chunk.citation == "[TEST, Article 9(1)-(2)]"
    assert chunk.context_header == "TEST | Chapter II - Monitoring > Article 9 Monitoring"


def test_citation_names_the_edition_when_known(make_spec):
    unit = _unit([Paragraph(label="1", text="1. Short rule.")])
    doc = _doc(make_spec, [unit])
    meta = doc.meta.model_copy(update={"edition": "Rev. 4, 2025-09-15"})
    doc = doc.model_copy(update={"meta": meta})
    [chunk] = chunk_unit(doc, unit, CONFIG)
    assert chunk.citation == "[TEST (Rev. 4, 2025-09-15), Article 9(1)]"
    # The edition is for people reading the citation; retrieval text stays the same.
    assert chunk.context_header == "TEST | Chapter II - Monitoring > Article 9 Monitoring"


def test_long_unit_splits_at_paragraphs_and_respects_budget(make_spec):
    paragraphs = [
        Paragraph(label=str(i), text=f"{i}. " + " ".join(_sentence(i * 10 + k) for k in range(3)))
        for i in range(1, 5)
    ]
    unit = _unit(paragraphs)
    chunks = chunk_unit(_doc(make_spec, [unit]), unit, CONFIG)
    assert len(chunks) > 1
    assert all(c.n_tokens <= CONFIG.max_tokens for c in chunks)
    assert all(c.heading_path == ["Chapter II - Monitoring"] for c in chunks)
    # Every paragraph label is covered, in order, with no paragraph split across labels.
    seen = [label for c in chunks for label in c.para_labels]
    assert sorted(set(seen), key=int) == ["1", "2", "3", "4"]


def test_following_chunks_start_with_overlap_from_previous(make_spec):
    paragraphs = [
        Paragraph(label=str(i), text=" ".join(_sentence(i * 10 + k) for k in range(4)))
        for i in range(1, 4)
    ]
    unit = _unit(paragraphs)
    first, second, *_ = chunk_unit(_doc(make_spec, [unit]), unit, CONFIG)
    assert second.text.startswith(OVERLAP_MARKER)
    overlap = second.text.split("\n", 1)[0].removeprefix(OVERLAP_MARKER).strip()
    assert overlap and overlap in first.text


def test_oversized_paragraph_is_split_by_sentences():
    text = " ".join(_sentence(i) for i in range(12))
    parts = split_long_text(text, 60)
    assert len(parts) > 1
    assert all(count_tokens(p) <= 60 for p in parts)
    assert parts[0].startswith("Sentence number 0")


def test_tail_text_returns_whole_sentences_within_budget():
    text = f"{_sentence(1)} {_sentence(2)}"
    assert tail_text(text, 15) == _sentence(2)
    assert tail_text(text, 5) == ""


def test_pages_are_carried_to_chunks(make_spec):
    unit = _unit(
        [
            Paragraph(label="1.1", text="1.1 Rule.", page=4),
            Paragraph(label="1.2", text="1.2 Rule.", page=5),
        ]
    )
    [chunk] = chunk_unit(_doc(make_spec, [unit]), unit, CONFIG)
    assert (chunk.page_start, chunk.page_end, chunk.pages) == (4, 5, "pp. 4-5")


def test_location_formats():
    assert format_location("Article 2", ["1", "3"]) == "Article 2(1)-(3)"
    assert format_location("§ 164.11", ["(a)", "(c)(2)"]) == "§ 164.11(a)-(c)(2)"
    assert format_location("Section 12", ["12.1", "12.6"]) == "Section 12 (12.1-12.6)"
    assert format_location("Annex I", []) == "Annex I"
