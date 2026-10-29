"""Small text helpers shared by the parsers and the chunker."""

from __future__ import annotations

import re

_WS_RE = re.compile(r"[ \t  -​ ]+")
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
# Sentence end followed by whitespace and something that starts a sentence or a point.
_SENTENCE_RE = re.compile(r"(?<=[.;:])\s+(?=[A-Z(\"'‘“])")

# A line that is only a paragraph/point label, e.g. "1.", "1a.", "(a)", "(iv)", "12.4", ".3".
LABEL_ONLY_RE = re.compile(r"^(?:\d{1,3}[a-z]?\.|\([a-zA-Z0-9]{1,4}\)|\d+(?:\.\d+)+\.?|\.\d+)$")
# Stricter version for PDFs, where "(1)" is usually an equation number, not a label.
NUMBER_ONLY_RE = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2})*\.?|\.\d{1,2})$")


def normalize_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def count_tokens(text: str) -> int:
    """Approximate token count: words plus punctuation marks.

    Deliberately model-independent. Real subword tokenizers give ~1.1-1.4x more tokens on
    English legal text, so max_tokens is a conservative budget, not an exact limit.
    """
    return len(_TOKEN_RE.findall(text))


def split_sentences(text: str) -> list[str]:
    return [s for s in (part.strip() for part in _SENTENCE_RE.split(text)) if s]


def merge_label_lines(lines: list[str], label_re: re.Pattern[str] = LABEL_ONLY_RE) -> list[str]:
    """Join a label that sits alone on its line with the line that follows it.

    Both HTML table layouts ("(a)" in one cell, text in the next) and OCR'd PDFs
    ("1.1.1" on one line, the clause on the next) separate a label from its text.
    """
    merged: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if label_re.match(line) and i + 1 < len(lines) and not label_re.match(lines[i + 1]):
            merged.append(f"{line} {lines[i + 1]}")
            i += 2
            continue
        merged.append(line)
        i += 1
    return merged


def join_wrapped_lines(lines: list[str]) -> str:
    """Join PDF lines into running text, repairing words hyphenated across line breaks."""
    text = ""
    for line in lines:
        if not text:
            text = line
        elif text.endswith("-") and line[:1].islower():
            text = text[:-1] + line
        else:
            text = f"{text} {line}"
    return text
