"""LLM-as-judge for faithfulness: is each claim actually supported by the passages it cites?

The verbatim-quote check proves a quote exists; it does not prove the statement around it says
what the quote says (e.g. a correct quote under a statement that changes "may" to "shall").
The judge reads each statement next to its cited passages and labels it.

Known limitation: the judge is the same model family as the answerer, which can be lenient
towards its own phrasing. Its labels are a measurement aid, spot-checked by hand, not ground
truth.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from marcopilot.answering.answer import AnswerResult
from marcopilot.answering.llm import LLMProvider, LLMUsage
from marcopilot.config import Effort
from marcopilot.models import Chunk

Verdict = Literal["supported", "partially_supported", "not_supported"]

JUDGE_SYSTEM = """\
You audit answers produced by a maritime regulations assistant. For each numbered claim you \
get the claim statement (possibly in Greek) and the full text of the passages it cites.

Label each claim:
- "supported": everything the statement asserts is stated in, or directly follows from, the \
cited passages.
- "partially_supported": the core is supported but the statement adds a detail, condition, \
number or scope that the passages do not contain, or drops a qualifier in a way that changes \
the meaning (e.g. "shall" vs "may", missing exemption or threshold).
- "not_supported": the passages do not support the statement, or contradict it.

Judge only against the cited passages, not your own knowledge, even if the statement is true \
in reality. Give a one-sentence reason for every label.
"""


class ClaimVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim_number: int
    verdict: Verdict
    reason: str


class JudgeOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdicts: list[ClaimVerdict]


def build_judge_message(result: AnswerResult, chunks_by_id: dict[str, Chunk]) -> str:
    parts = [f"<question>\n{result.question}\n</question>"]
    for number, claim in enumerate(result.claims, start=1):
        cited = [chunks_by_id[cid] for cid in claim.chunk_ids if cid in chunks_by_id]
        passages = "\n".join(
            f'<passage citation="{c.citation}">\n{c.text}\n</passage>' for c in cited
        )
        parts.append(
            f'<claim number="{number}">\n<statement>{claim.statement}</statement>\n'
            f"{passages or '<passage>(no valid passage cited)</passage>'}\n</claim>"
        )
    return "\n\n".join(parts)


def judge_claims(
    result: AnswerResult, provider: LLMProvider, effort: Effort
) -> tuple[list[ClaimVerdict | None], LLMUsage]:
    """One verdict with its reason per claim, in claim order (None if one was skipped)."""
    if not result.claims:
        return [], LLMUsage()
    chunks_by_id = {h.chunk.chunk_id: h.chunk for h in result.sources}
    output = provider.structured(
        JUDGE_SYSTEM, build_judge_message(result, chunks_by_id), JudgeOutput, effort
    )
    verdicts: list[ClaimVerdict | None] = [None] * len(result.claims)
    if output.data is not None:
        for item in output.data.verdicts:
            if 1 <= item.claim_number <= len(verdicts):
                verdicts[item.claim_number - 1] = item
    return verdicts, output.usage
