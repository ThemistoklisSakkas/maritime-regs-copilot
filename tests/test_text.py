from marcopilot.ingestion.text import (
    NUMBER_ONLY_RE,
    count_tokens,
    join_wrapped_lines,
    merge_label_lines,
    normalize_ws,
    split_sentences,
)


def test_normalize_ws_handles_non_breaking_spaces():
    assert normalize_ws("  5 000  gross\ttonnage ") == "5 000 gross tonnage"


def test_count_tokens_counts_words_and_punctuation():
    # Article 2 ( 1 ) , see below .
    assert count_tokens("Article 2(1), see below.") == 9


def test_split_sentences_keeps_points_together():
    text = "First rule applies. (a) point one; (b) point two."
    assert split_sentences(text) == ["First rule applies.", "(a) point one;", "(b) point two."]


def test_label_alone_on_a_line_is_merged_with_its_text():
    lines = ["1.", "This Regulation applies.", "(a)", "first point;", "plain line"]
    assert merge_label_lines(lines) == [
        "1. This Regulation applies.",
        "(a) first point;",
        "plain line",
    ]


def test_pdf_merge_does_not_swallow_equation_numbers():
    lines = ["(1)", "4.1 Mass of CO2", "1.1.1", "Company means the owner"]
    assert merge_label_lines(lines, NUMBER_ONLY_RE) == [
        "(1)",
        "4.1 Mass of CO2",
        "1.1.1 Company means the owner",
    ]


def test_join_wrapped_lines_repairs_hyphenation():
    assert join_wrapped_lines(["the ship shall be main-", "tained in a safe", "condition"]) == (
        "the ship shall be maintained in a safe condition"
    )
