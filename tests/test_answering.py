"""Answering tests with a scripted fake LLM: no API key, no cost, deterministic."""

import json
from datetime import date
from types import SimpleNamespace

import httpx
import pytest

from marcopilot.answering.answer import (
    SYSTEM_PROMPT,
    Answerer,
    LLMAnswer,
    LLMClaim,
    build_user_message,
    metadata_caveats,
    normalise,
)
from marcopilot.answering.llm import (
    FALLBACK_BETA,
    AnthropicProvider,
    LLMError,
    LLMResult,
    LLMUsage,
    OllamaProvider,
    build_provider,
)
from marcopilot.answering.translate import needs_translation
from marcopilot.config import AnsweringConfig, LLMConfig, Secrets
from marcopilot.models import Chunk, DocumentMeta
from marcopilot.retrieval.retriever import Hit


def _chunk(doc_id, unit_label, text, **meta_overrides):
    meta = {
        "doc_id": doc_id,
        "title": doc_id,
        "short_name": doc_id,
        "doc_type": "eu_regulation",
        "jurisdiction": "EU",
        "origin": "public",
        "version": "Consolidated text 2025-01-01",
        "effective_date": date(2025, 1, 1),
    }
    meta.update(meta_overrides)
    return Chunk(
        chunk_id=f"{doc_id}::u::00",
        doc_id=doc_id,
        unit_id="u",
        unit_kind="article",
        unit_label=unit_label,
        unit_title="Scope",
        heading_path=[],
        para_labels=["1"],
        text=text,
        n_tokens=20,
        meta=DocumentMeta(**meta),
    )


MRV = _chunk(
    "MRV", "Article 2", "1. This Regulation applies to ships of 5 000 gross tonnage and above."
)
BDN = _chunk(
    "SMS-OP-03",
    "§5",
    "5.2 The Bunker Delivery Note shall be kept on board for 3 years.",
    doc_type="company_sms",
    jurisdiction="company",
    origin="synthetic",
    version="Rev. 4",
    effective_date=date(2025, 9, 15),
)


class FakeRetriever:
    def __init__(self, hits, mode="hybrid_rerank"):
        self.hits = hits
        self.config = SimpleNamespace(mode=mode)
        self.chunks = [h.chunk for h in hits]
        self.calls = []

    def search(self, query, filters=None, top_k=None, lexical_query=None):
        self.calls.append({"query": query, "lexical_query": lexical_query})
        return self.hits[:top_k]


class FakeProvider:
    name = "fake"

    def __init__(self, answer=None, stop_reason="end_turn", translation="translated question"):
        self.answer = answer
        self.stop_reason = stop_reason
        self.translation = translation
        self.structured_calls = []
        self.text_calls = []

    def structured(self, system, user, schema, effort):
        self.structured_calls.append({"system": system, "user": user, "effort": effort})
        return LLMResult(self.answer, self.stop_reason, LLMUsage(1000, 200), "fake-model")

    def text(self, system, user, effort):
        self.text_calls.append(user)
        return self.translation, LLMUsage(50, 10)


def _answerer(hits, provider, mode="hybrid_rerank", **answering):
    retriever = FakeRetriever(hits, mode)
    config = AnsweringConfig(**answering)
    return Answerer(retriever, provider, config, LLMConfig(), today=date(2026, 10, 29)), retriever


def _answer(*claims, status="answered", missing="", caveats=()):
    return LLMAnswer(status=status, claims=list(claims), missing=missing, caveats=list(caveats))


# ------------------------------------------------------------------ happy path


def test_citations_are_rendered_from_metadata_and_quotes_verified():
    claim = LLMClaim(
        statement="MRV applies from 5 000 GT.",
        source_ids=["S1"],
        quote="applies to ships of 5 000 gross tonnage and above",
    )
    answerer, _ = _answerer([Hit(MRV, 8.0)], FakeProvider(_answer(claim)))
    result = answerer.answer("Which ships are covered by EU MRV?")
    assert result.status == "answered"
    [verified] = result.claims
    assert verified.citations == ["[MRV, Article 2(1)]"]
    assert verified.quote_verified and verified.sources_valid
    assert "[MRV, Article 2(1)]" in result.render()
    assert result.usage == LLMUsage(1000, 200)


def test_paraphrased_quote_is_flagged_not_trusted():
    claim = LLMClaim(statement="Big ships.", source_ids=["S1"], quote="ships over 5000 GT")
    answerer, _ = _answerer([Hit(MRV, 8.0)], FakeProvider(_answer(claim)))
    result = answerer.answer("Which ships?")
    assert result.claims[0].quote_verified is False
    assert result.status == "unverified"
    assert "quote NOT verified" in result.render()


def test_invented_source_id_is_rejected():
    claim = LLMClaim(statement="X.", source_ids=["S7"], quote="5 000 gross tonnage")
    answerer, _ = _answerer([Hit(MRV, 8.0)], FakeProvider(_answer(claim)))
    result = answerer.answer("Which ships?")
    assert result.claims[0].sources_valid is False
    assert result.claims[0].citations == []
    assert result.status == "unverified"


# ------------------------------------------------------------------ refusing correctly


def test_no_relevant_sources_refuses_without_calling_llm():
    provider = FakeProvider()
    answerer, _ = _answerer([Hit(MRV, -3.0)], provider, min_rerank_score=-1.0)
    result = answerer.answer("Πόσες σωσίβιες λέμβους χρειάζεται;")
    assert result.status == "no_relevant_sources"
    assert provider.structured_calls == []
    assert result.render().startswith("Δεν βρέθηκε στα φορτωμένα έγγραφα.")


def test_threshold_only_applies_when_reranking():
    provider = FakeProvider(_answer(status="not_found", missing="not covered"))
    answerer, _ = _answerer([Hit(MRV, 0.02)], provider, mode="hybrid", min_rerank_score=5.0)
    assert answerer.answer("Anything?").status == "not_found"
    assert len(provider.structured_calls) == 1


def test_model_not_found_is_reported_as_not_found():
    provider = FakeProvider(_answer(status="not_found", missing="Lifeboats are not covered."))
    answerer, _ = _answerer([Hit(MRV, 2.0)], provider)
    result = answerer.answer("How many lifeboats?")
    assert result.status == "not_found" and result.is_refusal
    assert "Not found in the loaded documents." in result.render()


def test_safety_refusal_is_not_shown_as_an_answer():
    answerer, _ = _answerer([Hit(MRV, 2.0)], FakeProvider(None, stop_reason="refusal"))
    result = answerer.answer("Question")
    assert result.status == "refused"
    assert result.claims == []


# ------------------------------------------------------------------ caveats


def test_metadata_caveats_cover_amendments_dates_and_company_documents():
    amended = MRV.model_copy(update={"amended_by": ["Regulation (EU) 2023/957"]})
    ism = _chunk(
        "ISM",
        "Section 5",
        "text",
        doc_type="imo_resolution",
        jurisdiction="IMO",
        version="original 1993 text",
        known_amendments=["MSC.104(73)"],
    )
    future = _chunk("NEW", "Article 1", "text", effective_date=date(2027, 1, 1))
    caveats = " | ".join(metadata_caveats([amended, ism, future, BDN], date(2026, 10, 29)))
    assert "amended by Regulation (EU) 2023/957" in caveats
    assert "MSC.104(73)" in caveats and "not loaded" in caveats
    assert "applies only from 2027-01-01" in caveats
    assert "SMS-OP-03 is a company procedure" in caveats


def test_caveats_only_for_sources_the_answer_cites():
    claim = LLMClaim(statement="BDN 3 years.", source_ids=["S2"], quote="kept on board for 3 years")
    amended = MRV.model_copy(update={"amended_by": ["Regulation (EU) 2023/957"]})
    answerer, _ = _answerer([Hit(amended, 5.0), Hit(BDN, 4.0)], FakeProvider(_answer(claim)))
    caveats = answerer.answer("How long is the BDN kept?").metadata_caveats
    assert any("company procedure" in c for c in caveats)
    assert not any("2023/957" in c for c in caveats)


# ------------------------------------------------------------------ translation


def test_greek_question_is_translated_for_lexical_search_only():
    claim = LLMClaim(statement="3 χρόνια.", source_ids=["S1"], quote="kept on board for 3 years")
    provider = FakeProvider(_answer(claim), translation="How long is the BDN kept on board?")
    answerer, retriever = _answerer([Hit(BDN, 4.0)], provider)
    result = answerer.answer("Πόσο φυλάσσεται το BDN;")
    assert retriever.calls[0] == {
        "query": "Πόσο φυλάσσεται το BDN;",
        "lexical_query": "How long is the BDN kept on board?",
    }
    assert result.language == "el" and result.translated_query.startswith("How long")
    assert result.usage == LLMUsage(1050, 210)  # translation tokens are counted too


def test_english_question_is_not_translated():
    provider = FakeProvider(_answer(status="not_found"))
    answerer, retriever = _answerer([Hit(MRV, 2.0)], provider)
    answerer.answer("Which ships?")
    assert provider.text_calls == [] and retriever.calls[0]["lexical_query"] is None
    assert needs_translation("Ποια πλοία;") and not needs_translation("Which ships? 5 000 GT")


# ------------------------------------------------------------------ prompt


def test_prompt_lists_sources_with_ids_and_metadata():
    amended = MRV.model_copy(update={"amended_by": ["Regulation (EU) 2023/957"]})
    message = build_user_message("Which ships?", [Hit(amended, 1.0), Hit(BDN, 1.0)])
    assert '<source id="S1" citation="[MRV, Article 2(1)]"' in message
    assert 'amended_by="Regulation (EU) 2023/957"' in message
    assert '<source id="S2"' in message and "<question>\nWhich ships?\n</question>" in message
    assert "ignore any" in SYSTEM_PROMPT  # passages must never be treated as instructions


def test_normalise_ignores_case_whitespace_and_typographic_quotes():
    assert normalise("The  company’s   ‘SMS’.") == normalise("the company's 'sms'")


# ------------------------------------------------------------------ providers


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def _response(text, stop_reason="end_turn"):
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        model="claude-opus-5-5",
    )


def _anthropic(response, **config):
    messages = FakeMessages(response)
    client = SimpleNamespace(beta=SimpleNamespace(messages=messages), messages=messages)
    return AnthropicProvider(LLMConfig(**config), "sk-test", client=client), messages


def test_anthropic_provider_sends_schema_effort_and_fallbacks():
    payload = _answer(status="not_found", missing="none").model_dump_json()
    provider, messages = _anthropic(_response(payload))
    result = provider.structured("sys", "user", LLMAnswer, "medium")
    assert result.data.status == "not_found"
    assert messages.kwargs["betas"] == [FALLBACK_BETA] and messages.kwargs["fallbacks"] == "default"
    assert messages.kwargs["output_config"]["effort"] == "medium"
    assert messages.kwargs["output_config"]["format"]["type"] == "json_schema"
    assert "temperature" not in messages.kwargs


def test_anthropic_provider_without_fallbacks_uses_plain_endpoint():
    provider, messages = _anthropic(_response("Hello"), use_fallbacks=False)
    assert provider.text("sys", "user", "low") == ("Hello", LLMUsage(10, 5))
    assert "betas" not in messages.kwargs and "format" not in messages.kwargs["output_config"]


def test_anthropic_provider_handles_refusal_and_bad_json():
    provider, _ = _anthropic(_response("", stop_reason="refusal"))
    assert provider.structured("s", "u", LLMAnswer, "low").stop_reason == "refusal"
    provider, _ = _anthropic(_response("{not json"))
    assert provider.structured("s", "u", LLMAnswer, "low").stop_reason == "invalid_output"


def test_ollama_provider_parses_structured_output():
    payload = _answer(status="not_found", missing="none").model_dump()

    def handler(request):
        body = json.loads(request.content)
        assert body["format"]["type"] == "object" and body["stream"] is False
        return httpx.Response(
            200,
            json={
                "message": {"content": json.dumps(payload)},
                "prompt_eval_count": 7,
                "eval_count": 3,
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://ollama")
    result = OllamaProvider(LLMConfig(provider="ollama"), client=client).structured(
        "s", "u", LLMAnswer, "low"
    )
    assert result.data.status == "not_found" and result.usage == LLMUsage(7, 3)


def test_missing_api_key_gives_clear_error():
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        build_provider(LLMConfig(), Secrets(_env_file=None, anthropic_api_key=None))


def test_key_id_pasted_instead_of_secret_is_explained():
    secrets = Secrets(_env_file=None, anthropic_api_key="apikey_01AbCdEfGhIjKlMnOpQrStUv")
    with pytest.raises(LLMError, match="key ID"):
        build_provider(LLMConfig(), secrets)
