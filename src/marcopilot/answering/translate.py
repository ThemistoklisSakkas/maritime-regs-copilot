"""Query translation for the lexical retrieval leg.

The documents are in English. BM25 cannot match "καρίνα" to "keel", so a non-English question
is translated before keyword search. Only the search changes: the answer is still written in
the user's language, and the original question still drives the embedding search.
"""

from __future__ import annotations

import re

from marcopilot.answering.llm import LLMProvider, LLMUsage
from marcopilot.config import Effort

_GREEK_RE = re.compile(r"[Ͱ-Ͽἀ-῿]")

TRANSLATION_SYSTEM = (
    "You translate questions from ship officers and ship managers into English, for a keyword "
    "search over maritime regulations (EU, US CFR, IMO) and company SMS procedures. "
    "Use the standard English maritime and regulatory terms (e.g. under keel clearance, "
    "Bunker Delivery Note, officer of the watch, surrender of allowances). Keep regulation "
    "names, article numbers, acronyms and numbers unchanged. Output only the translated "
    "question, nothing else."
)


def needs_translation(question: str) -> bool:
    return bool(_GREEK_RE.search(question))


def translate_query(
    question: str, provider: LLMProvider, effort: Effort
) -> tuple[str | None, LLMUsage]:
    """English version of the question, or None when it is already English."""
    if not needs_translation(question):
        return None, LLMUsage()
    text, usage = provider.text(TRANSLATION_SYSTEM, question, effort)
    return (text or None), usage
