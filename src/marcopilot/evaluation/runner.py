"""Run the golden set against named configurations and summarise the metrics.

Two levels:
- retrieval-only (free, local models only, plus cached Greek translations);
- end-to-end answers (paid API calls), optionally judged for faithfulness.

Per-question records contain answer text and source quotes, so they are written to
data/processed/eval_runs/ (gitignored). Only aggregate numbers go into RESULTS.md.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from marcopilot.answering.answer import Answerer, AnswerResult
from marcopilot.answering.llm import LLMProvider, LLMUsage, cost_usd
from marcopilot.answering.translate import needs_translation, translate_query
from marcopilot.config import AppConfig
from marcopilot.evaluation.golden import GoldenQuestion
from marcopilot.evaluation.judge import judge_claims
from marcopilot.evaluation.metrics import (
    first_match_rank,
    flags_present,
    key_fact_recall,
)
from marcopilot.models import Chunk
from marcopilot.retrieval.dense import SentenceTransformerEmbedder
from marcopilot.retrieval.rerank import CrossEncoderReranker
from marcopilot.retrieval.retriever import Retriever

# Configurations compared in Phase 4. Each pins every field it depends on, so a later change
# of default in settings.yaml cannot silently change what a configuration means.
CONFIGS: dict[str, dict[str, dict[str, Any]]] = {
    "baseline": {
        "retrieval": {"mode": "hybrid_rerank"},
        "answering": {"expand_units": False},
    },
    "expand": {
        "retrieval": {"mode": "hybrid_rerank"},
        "answering": {"expand_units": True},
    },
    "no_rerank": {
        "retrieval": {"mode": "hybrid"},
        "answering": {"expand_units": False},
    },
}

REFUSED = {"not_found", "no_relevant_sources"}
ANSWERED = {"answered", "partial"}
# Rough per-question cost for the confirmation prompt, from the Phase 3 live runs.
EST_ANSWER_USD = 0.05
EST_JUDGE_USD = 0.02


def apply_overrides(config: AppConfig, overrides: dict[str, dict[str, Any]]) -> AppConfig:
    update = {
        section: getattr(config, section).model_copy(update=values)
        for section, values in overrides.items()
    }
    return config.model_copy(update=update)


def estimate_cost(n_questions: int, n_configs: int, judge: bool) -> float:
    return n_questions * n_configs * (EST_ANSWER_USD + (EST_JUDGE_USD if judge else 0.0))


class TranslationCache:
    """Translate each Greek question once and reuse it across configurations and runs."""

    def __init__(self, path: Path, provider: LLMProvider | None, effort: str) -> None:
        self.path = path
        self.provider = provider
        self.effort = effort
        self.usage = LLMUsage()
        self._cache: dict[str, str] = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        )

    def get(self, question: str) -> str | None:
        if not needs_translation(question):
            return None
        if question not in self._cache:
            if self.provider is None:
                return None
            translated, usage = translate_query(question, self.provider, self.effort)
            self.usage = self.usage + usage
            self._cache[question] = translated or ""
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(self._cache, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return self._cache[question] or None


class EvalSetup:
    """Shares chunks and loaded models across configurations."""

    def __init__(self, base: AppConfig, chunks: list[Chunk], provider: LLMProvider | None):
        retrieval = base.retrieval
        self.base = base
        self.chunks = chunks
        self.provider = provider
        self.embedder = SentenceTransformerEmbedder(
            retrieval.embedding_model,
            retrieval.embedding_query_prefix,
            retrieval.embedding_passage_prefix,
        )
        self.reranker = CrossEncoderReranker(retrieval.reranker_model)

    def answerer(self, name: str) -> tuple[Answerer, AppConfig]:
        config = apply_overrides(self.base, CONFIGS[name])
        retriever = Retriever(
            self.chunks, config.retrieval, self.embedder, self.reranker, config.paths.processed_dir
        )
        return Answerer(retriever, self.provider, config.answering, config.llm), config


# --------------------------------------------------------------------------- retrieval level


@dataclass
class RetrievalRow:
    config: str
    n: int
    unit_hit: float  # expected Article/section among the top-k retrieved chunks
    para_hit: float  # the paragraph holding the answer among the top-k retrieved chunks
    para_in_context: float  # ... among the passages the LLM would see (after expansion)
    para_mrr: float
    mean_context_tokens: float
    gate_blocks_unanswerable: float  # out-of-scope questions stopped before any LLM call
    gate_blocks_answerable: float  # answerable questions wrongly stopped by the threshold


def retrieval_eval(
    setup: EvalSetup, names: list[str], questions: list[GoldenQuestion], cache: TranslationCache
) -> list[RetrievalRow]:
    rows = []
    answerable = [q for q in questions if q.answerable]
    unanswerable = [q for q in questions if not q.answerable]
    for name in names:
        answerer, _ = setup.answerer(name)
        prepared = {
            q.id: answerer.prepare(q.question, translated=cache.get(q.question)) for q in questions
        }
        unit_ranks, para_ranks, in_context, tokens = [], [], [], []
        for q in answerable:
            result = prepared[q.id]
            retrieved = [h.chunk for h in result.retrieved]
            unit_ranks.append(first_match_rank(retrieved, q.expected, paragraph_level=False))
            para_ranks.append(first_match_rank(retrieved, q.expected, paragraph_level=True))
            context = [h.chunk for h in result.sources]
            in_context.append(first_match_rank(context, q.expected, True) is not None)
            tokens.append(sum(c.n_tokens for c in context))
        rows.append(
            RetrievalRow(
                config=name,
                n=len(answerable),
                unit_hit=_share(r is not None for r in unit_ranks),
                para_hit=_share(r is not None for r in para_ranks),
                para_in_context=_share(in_context),
                para_mrr=statistics.fmean(1 / r if r else 0.0 for r in para_ranks),
                mean_context_tokens=statistics.fmean(tokens),
                gate_blocks_unanswerable=_share(not prepared[q.id].sources for q in unanswerable),
                gate_blocks_answerable=_share(not prepared[q.id].sources for q in answerable),
            )
        )
    return rows


# --------------------------------------------------------------------------- answer level


@dataclass
class AnswerRecord:
    config: str
    id: str
    role: str
    lang: str
    answerable: bool
    status: str
    answer_text: str
    unit_hit: bool
    para_hit: bool
    citation_correct: bool | None  # answered: a verified claim cites the expected paragraph
    key_fact_recall: float | None
    flags_ok: bool | None
    claims: int
    claims_verified: int
    verdicts: list[str | None] = field(default_factory=list)
    verdict_reasons: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    timings: dict[str, float] = field(default_factory=dict)
    error: str = ""


def score(
    name: str, q: GoldenQuestion, result: AnswerResult, judged: list, config: AppConfig
) -> AnswerRecord:
    retrieved = [h.chunk for h in result.retrieved]
    verified = [c for c in result.claims if c.quote_verified and c.sources_valid]
    by_id = {h.chunk.chunk_id: h.chunk for h in result.sources}
    answered = result.status in ANSWERED
    citation_correct = None
    if q.answerable and answered:
        cited = [by_id[cid] for c in verified for cid in c.chunk_ids if cid in by_id]
        citation_correct = first_match_rank(cited, q.expected, paragraph_level=True) is not None
    claims_text = " ".join(f"{c.statement} {c.quote}" for c in result.claims)
    return AnswerRecord(
        config=name,
        id=q.id,
        role=q.role,
        lang=q.lang,
        answerable=q.answerable,
        status=result.status,
        answer_text=result.render(),
        unit_hit=q.answerable and first_match_rank(retrieved, q.expected, False) is not None,
        para_hit=q.answerable and first_match_rank(retrieved, q.expected, True) is not None,
        citation_correct=citation_correct,
        key_fact_recall=key_fact_recall(q, claims_text if answered else ""),
        flags_ok=flags_present(q, result.metadata_caveats) if answered else None,
        claims=len(result.claims),
        claims_verified=len(verified),
        verdicts=[v.verdict if v else None for v in judged],
        verdict_reasons=[v.reason if v else "" for v in judged],
        sources=[h.chunk.chunk_id for h in result.sources],
        input_tokens=result.usage.input_tokens,
        output_tokens=result.usage.output_tokens,
        cost_usd=cost_usd(result.usage, config.llm),
        latency_s=result.latency_s,
        timings=result.timings,
    )


def answer_eval(
    setup: EvalSetup,
    name: str,
    questions: list[GoldenQuestion],
    cache: TranslationCache,
    judge: bool,
    progress=print,
) -> list[AnswerRecord]:
    import anthropic

    answerer, config = setup.answerer(name)
    records = []
    for number, q in enumerate(questions, start=1):
        try:
            result = answerer.answer(q.question, translated=cache.get(q.question))
            judged, judge_usage = [], LLMUsage()
            if judge and result.claims:
                judged, judge_usage = judge_claims(result, setup.provider, config.llm.answer_effort)
            record = score(name, q, result, judged, config)
            record.cost_usd += cost_usd(judge_usage, config.llm)
        except (
            anthropic.RateLimitError,
            anthropic.InternalServerError,
            anthropic.APIConnectionError,
        ) as exc:
            record = AnswerRecord(
                name,
                q.id,
                q.role,
                q.lang,
                q.answerable,
                "error",
                "",
                False,
                False,
                None,
                None,
                None,
                0,
                0,
                error=type(exc).__name__,
            )
        records.append(record)
        progress(
            f"[{name}] {number}/{len(questions)} {q.id} {record.status} "
            f"${record.cost_usd:.3f} {record.latency_s:.0f}s"
        )
    return records


def _share(values) -> float:
    values = list(values)
    return sum(bool(v) for v in values) / len(values) if values else float("nan")


def _mean(values) -> float:
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else float("nan")


def summarize(records: list[AnswerRecord]) -> dict[str, float]:
    """Rates are over completed questions: a dropped connection says nothing about the system."""
    errors = [r for r in records if r.status == "error"]
    completed = [r for r in records if r.status != "error"]
    answerable = [r for r in completed if r.answerable]
    unanswerable = [r for r in completed if not r.answerable]
    answered = [r for r in answerable if r.status in ANSWERED]
    verdicts = [v for r in completed for v in r.verdicts if v is not None]
    with_facts = [r for r in answerable if r.key_fact_recall is not None]
    return {
        "questions": len(records),
        "connection_errors": len(errors),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "retrieval_para_hit@5": _share(r.para_hit for r in answerable),
        "answer_rate": _share(r.status in ANSWERED for r in answerable),
        "false_refusal_rate": _share(r.status in REFUSED for r in answerable),
        "correct_refusal_rate": _share(r.status in REFUSED for r in unanswerable),
        "answered_out_of_scope": _share(r.status in ANSWERED for r in unanswerable),
        "citation_accuracy": _share(r.citation_correct for r in answered),
        "key_fact_recall": _mean(r.key_fact_recall for r in with_facts),
        "quote_verified_rate": (
            sum(r.claims_verified for r in completed) / total_claims
            if (total_claims := sum(r.claims for r in completed))
            else float("nan")
        ),
        "faithfulness_supported": _share(v == "supported" for v in verdicts),
        "partially_supported": _share(v == "partially_supported" for v in verdicts),
        "hallucination_rate": _share(v == "not_supported" for v in verdicts),
        "flag_compliance": _share(r.flags_ok for r in answered if r.flags_ok is not None),
        "refused_or_unverified": sum(r.status in {"refused", "unverified"} for r in completed),
        "cost_usd": sum(r.cost_usd for r in records),
        "mean_latency_s": _mean(r.latency_s for r in completed),
        "mean_answer_s": _mean(r.timings.get("answer_s") for r in records),
        "mean_retrieve_s": _mean(r.timings.get("retrieve_s") for r in records),
    }


def save_run(out_dir: Path, records: list[AnswerRecord], summaries: dict[str, dict]) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = out_dir / "eval_runs" / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "records.jsonl").open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
    (run_dir / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    return run_dir
