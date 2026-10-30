"""Evaluation tests: metric definitions, golden-set integrity, unit expansion and the judge."""

import math
from datetime import date

import pytest

from marcopilot.answering.answer import AnswerResult, VerifiedClaim, expand_units
from marcopilot.answering.llm import LLMResult, LLMUsage
from marcopilot.config import AppConfig, load_config
from marcopilot.evaluation.golden import Evidence, GoldenQuestion, load_golden_set
from marcopilot.evaluation.judge import JudgeOutput, build_judge_message, judge_claims
from marcopilot.evaluation.metrics import (
    chunk_matches,
    first_match_rank,
    flags_present,
    key_fact_recall,
    label_matches,
)
from marcopilot.evaluation.runner import (
    CONFIGS,
    AnswerRecord,
    TranslationCache,
    apply_overrides,
    estimate_cost,
    summarize,
)
from marcopilot.models import Chunk, DocumentMeta
from marcopilot.retrieval.retriever import Hit


def _chunk(doc, unit, index, labels, tokens=100, text="text"):
    meta = DocumentMeta(
        doc_id=doc,
        title=doc,
        short_name=doc,
        doc_type="eu_regulation",
        jurisdiction="EU",
        origin="public",
        version="v1",
        effective_date=date(2025, 1, 1),
    )
    return Chunk(
        chunk_id=f"{doc}::{unit}::{index:02d}",
        doc_id=doc,
        unit_id=unit,
        unit_kind="article",
        unit_label=f"Article {unit}",
        unit_title="",
        heading_path=[],
        para_labels=labels,
        text=text,
        n_tokens=tokens,
        meta=meta,
    )


def _question(**fields):
    base = {
        "id": "q",
        "role": "hsqe",
        "lang": "en",
        "question": "?",
        "answerable": True,
        "expected": [{"unit": "D::2", "paras": ["1"]}],
    }
    base.update(fields)
    return GoldenQuestion(**base)


# ------------------------------------------------------------------ matching rules


@pytest.mark.parametrize(
    ("expected", "label", "match"),
    [
        ("1", "1", True),
        ("1", "1a", False),
        ("1", "10", False),
        ("1a", "1a", True),
        ("(a)", "(a)", True),
        ("(a)", "(a)(2)", True),
        ("(a)", "(b)", False),
        ("1.1", "1.1.2", True),
        ("1.1", "1.10", False),
        ("12.4", "12.4", True),
    ],
)
def test_label_matching(expected, label, match):
    assert label_matches(expected, label) is match


def test_paragraph_level_is_stricter_than_unit_level():
    exclusions = _chunk("D", "2", 2, ["6", "7"])  # same Article, wrong paragraphs
    evidence = [Evidence(unit="D::2", paras=["1"])]
    assert chunk_matches(exclusions, evidence, paragraph_level=False)
    assert not chunk_matches(exclusions, evidence, paragraph_level=True)
    scope = _chunk("D", "2", 0, ["1", "2"])
    assert first_match_rank([exclusions, scope], evidence, paragraph_level=True) == 2


def test_evidence_without_paras_matches_whole_unit():
    assert chunk_matches(_chunk("D", "32", 0, []), [Evidence(unit="D::32")], True)


def test_key_facts_accept_alternative_spellings():
    q = _question(key_facts=["5 000|5000|5.000", "2025"])
    assert key_fact_recall(q, "πλοία άνω των 5.000 GT από το 2025") == 1.0
    assert key_fact_recall(q, "ships above 5000 GT") == 0.5
    assert key_fact_recall(_question(), "anything") is None


def test_flags_come_from_metadata_caveats():
    q = _question(flags=["amendment", "company"])
    caveats = [
        "MRV Article 2 has been amended by Regulation (EU) 2023/957; ...",
        "SMS-OP-03 is a company procedure (Rev. 4, ...), not a regulation.",
    ]
    assert flags_present(q, caveats) is True
    assert flags_present(q, caveats[:1]) is False
    assert flags_present(_question(), caveats) is None


def test_unanswerable_question_cannot_list_evidence():
    with pytest.raises(ValueError):
        _question(answerable=False)


# ------------------------------------------------------------------ golden set integrity


def test_golden_set_is_valid_and_balanced():
    questions = load_golden_set()
    assert len(questions) >= 50
    assert sum(not q.answerable for q in questions) >= 8
    assert {q.role for q in questions} == {
        "bridge",
        "engine",
        "hsqe",
        "superintendent",
        "chartering",
    }
    assert sum(q.lang == "el" for q in questions) >= 10


def test_every_expected_paragraph_exists_in_the_chunks():
    from marcopilot.ingestion.pipeline import CHUNKS_FILE, load_chunks

    processed = load_config().paths.processed_dir
    if not (processed / CHUNKS_FILE).exists():
        pytest.skip("run `marcopilot ingest` first")
    chunks = load_chunks(processed)
    problems = []
    for q in load_golden_set():
        for evidence in q.expected:
            unit_chunks = [c for c in chunks if f"{c.doc_id}::{c.unit_id}" == evidence.unit]
            if not unit_chunks:
                problems.append(f"{q.id}: unit {evidence.unit} not found")
            elif not any(chunk_matches(c, [evidence], True) for c in unit_chunks):
                problems.append(f"{q.id}: paras {evidence.paras} not in {evidence.unit}")
    assert problems == []


# ------------------------------------------------------------------ unit expansion


def test_expansion_adds_siblings_of_retrieved_unit_within_budget():
    art2 = [_chunk("D", "2", i, [str(i)]) for i in range(3)]
    other = _chunk("D", "9", 0, ["1"])
    hits = [Hit(art2[2], 5.0), Hit(other, 4.0)]
    expanded = expand_units(hits, [*art2, other], budget_tokens=400)
    assert [h.chunk.chunk_id for h in expanded] == ["D::2::00", "D::2::01", "D::2::02", "D::9::00"]
    assert expanded[0].score == 5.0  # siblings inherit the parent's score
    tight = expand_units(hits, [*art2, other], budget_tokens=300)
    assert [h.chunk.chunk_id for h in tight] == ["D::2::00", "D::2::02", "D::9::00"]


def test_expansion_never_drops_retrieved_chunks():
    big = _chunk("D", "2", 0, ["1"], tokens=900)
    expanded = expand_units([Hit(big, 1.0)], [big], budget_tokens=100)
    assert [h.chunk.chunk_id for h in expanded] == ["D::2::00"]


# ------------------------------------------------------------------ judge


class ScriptedJudge:
    name = "judge"

    def structured(self, system, user, schema, effort):
        self.user = user
        data = JudgeOutput.model_validate(
            {
                "verdicts": [
                    {"claim_number": 1, "verdict": "supported", "reason": "ok"},
                    {"claim_number": 2, "verdict": "not_supported", "reason": "adds a threshold"},
                    {"claim_number": 9, "verdict": "supported", "reason": "out of range, ignored"},
                ]
            }
        )
        return LLMResult(data, "end_turn", LLMUsage(100, 20), "judge")


def _result_with_claims():
    passage = _chunk("D", "2", 0, ["1"], text="This Regulation applies to ships above 5 000 GT.")
    claims = [
        VerifiedClaim(
            "Applies above 5 000 GT.",
            ["[D, Article 2(1)]"],
            [passage.chunk_id],
            "ships above 5 000 GT",
            True,
            True,
        ),
        VerifiedClaim(
            "Applies above 400 GT.",
            ["[D, Article 2(1)]"],
            [passage.chunk_id],
            "ships above 5 000 GT",
            True,
            True,
        ),
    ]
    return AnswerResult(
        "Which ships?", "en", "answered", claims=claims, sources=[Hit(passage, 3.0)]
    )


def test_judge_message_pairs_each_claim_with_its_passages():
    message = build_judge_message(
        _result_with_claims(), {"D::2::00": _result_with_claims().sources[0].chunk}
    )
    assert '<claim number="1">' in message and '<claim number="2">' in message
    assert message.count("This Regulation applies to ships above 5 000 GT.") == 2


def test_judge_verdicts_are_mapped_to_claims():
    verdicts, usage = judge_claims(_result_with_claims(), ScriptedJudge(), "low")
    assert [v.verdict for v in verdicts] == ["supported", "not_supported"]
    assert verdicts[1].reason == "adds a threshold"
    assert usage == LLMUsage(100, 20)


# ------------------------------------------------------------------ summary


def _record(**fields):
    base = dict(
        config="c",
        id="q",
        role="hsqe",
        lang="en",
        answerable=True,
        status="answered",
        answer_text="",
        unit_hit=True,
        para_hit=True,
        citation_correct=True,
        key_fact_recall=1.0,
        flags_ok=None,
        claims=2,
        claims_verified=2,
    )
    base.update(fields)
    return AnswerRecord(**base)


def test_summary_metrics():
    records = [
        _record(id="a", verdicts=["supported", "supported"]),
        _record(
            id="b",
            status="partial",
            citation_correct=False,
            key_fact_recall=0.5,
            verdicts=["supported", "not_supported"],
        ),
        _record(
            id="c",
            status="not_found",
            citation_correct=None,
            key_fact_recall=0.0,
            para_hit=False,
            claims=0,
            claims_verified=0,
        ),
        _record(
            id="d",
            answerable=False,
            status="no_relevant_sources",
            citation_correct=None,
            key_fact_recall=None,
            claims=0,
            claims_verified=0,
        ),
        _record(
            id="e",
            answerable=False,
            status="answered",
            citation_correct=None,
            key_fact_recall=None,
            claims=1,
            claims_verified=0,
        ),
    ]
    s = summarize(records)
    assert s["answer_rate"] == pytest.approx(2 / 3)
    assert s["false_refusal_rate"] == pytest.approx(1 / 3)
    assert s["correct_refusal_rate"] == 0.5 and s["answered_out_of_scope"] == 0.5
    assert s["citation_accuracy"] == 0.5
    assert s["key_fact_recall"] == pytest.approx(0.5)
    assert s["quote_verified_rate"] == pytest.approx(4 / 5)
    assert s["hallucination_rate"] == 0.25
    assert math.isnan(s["flag_compliance"])


def test_connection_errors_do_not_count_as_wrong_refusals():
    common = dict(
        answerable=False, citation_correct=None, key_fact_recall=None, claims=0, claims_verified=0
    )
    records = [
        _record(id="a", status="not_found", **common),
        _record(id="b", status="error", **common),
    ]
    summary = summarize(records)
    assert summary["correct_refusal_rate"] == 1.0
    assert summary["connection_errors"] == 1


# ------------------------------------------------------------------ runner helpers


def test_overrides_change_only_named_fields():
    config = apply_overrides(AppConfig(), {"answering": {"expand_units": True}})
    assert config.answering.expand_units is True
    assert config.answering.max_sources == AppConfig().answering.max_sources
    assert config.retrieval == AppConfig().retrieval


def test_configurations_do_not_depend_on_the_settings_default():
    for default in (True, False):
        base = apply_overrides(AppConfig(), {"answering": {"expand_units": default}})
        assert apply_overrides(base, CONFIGS["baseline"]).answering.expand_units is False
        assert apply_overrides(base, CONFIGS["expand"]).answering.expand_units is True


def test_cost_estimate_scales_with_configs_and_judge():
    assert estimate_cost(10, 2, judge=True) > estimate_cost(10, 2, judge=False) > 0


class CountingTranslator:
    name = "t"
    calls = 0

    def text(self, system, user, effort):
        self.calls += 1
        return "translated", LLMUsage(5, 1)


def test_translation_cache_translates_greek_once(tmp_path):
    provider = CountingTranslator()
    cache = TranslationCache(tmp_path / "t.json", provider, "low")
    assert cache.get("Which ships?") is None
    assert cache.get("Ποια πλοία;") == "translated"
    assert TranslationCache(tmp_path / "t.json", None, "low").get("Ποια πλοία;") == "translated"
    cache.get("Ποια πλοία;")
    assert provider.calls == 1
