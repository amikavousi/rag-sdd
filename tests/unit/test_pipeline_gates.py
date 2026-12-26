from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from rag.config import RagSettings
from rag.errors import ContractValidationError
from rag.pipeline.query import REFUSAL_MESSAGE, QueryPipeline
from rag.schemas import Citation, QueryMeta, QueryResponse, RetrievedChunk

from tests.unit.fakes import FakeLLMProvider, StaticRetriever, make_chunk, make_retrieved

SETTINGS = RagSettings(_env_file=None, rag_top_k=5, rag_min_score_threshold=0.2)


def _retrieved(relevance: float = 0.9) -> list[RetrievedChunk]:
    return [
        make_retrieved(make_chunk("c1", "متن یک", doc_id="12/34", source_file="a.docx", section="ماده 1"), relevance),
        make_retrieved(make_chunk("c2", "متن دو", doc_id="FAQ-1", source_file="faq.txt", section="سوال 1"), 0.5),
    ]


def _answer(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "status": "answered",
        "answer": "پاسخ مستند",
        "citations": [{"doc_id": "12/34", "section": "ماده 1"}],
        "policy_notes": ["یادداشت انطباقی"],
    }
    payload.update(overrides)
    return payload


def _pipeline(llm: FakeLLMProvider, retrieved: list[RetrievedChunk]) -> QueryPipeline:
    return QueryPipeline(StaticRetriever(retrieved), llm, SETTINGS)


def test_threshold_gate_refuses_without_calling_llm() -> None:
    llm = FakeLLMProvider(_answer())
    response = _pipeline(llm, _retrieved(relevance=0.1)[:1]).answer("پرسش")
    assert llm.calls == 0
    assert (response.status, response.citations, response.answer) == ("unanswerable", [], REFUSAL_MESSAGE)
    assert response.meta.top_score == pytest.approx(0.1)


def test_empty_retrieval_refuses_without_calling_llm() -> None:
    llm = FakeLLMProvider(_answer())
    assert _pipeline(llm, []).answer("پرسش").status == "unanswerable"
    assert llm.calls == 0


def test_answered_response_takes_source_file_from_retrieved_chunks() -> None:
    llm = FakeLLMProvider(_answer(citations=[{"doc_id": "۱۲/۳۴", "section": "ماده ۱"}]))
    response = _pipeline(llm, _retrieved()).answer("  پرسش  ")
    assert response.query == "  پرسش  "
    assert response.status == "answered"
    assert response.citations == [Citation(doc_id="12/34", source_file="a.docx", section="ماده 1")]
    assert response.policy_notes == ["یادداشت انطباقی"]
    assert response.meta == QueryMeta(top_score=0.9, model="fake-llm")


def test_citation_whitelist_rejects_unknown_doc_id() -> None:
    llm = FakeLLMProvider(_answer(citations=[{"doc_id": "INVENTED", "section": "ماده 1"}]))
    with pytest.raises(ContractValidationError):
        _pipeline(llm, _retrieved()).answer("پرسش")


def test_closed_schema_rejects_extra_keys_and_bad_status() -> None:
    with pytest.raises(ContractValidationError):
        _pipeline(FakeLLMProvider(_answer(confidence=0.9)), _retrieved()).answer("پرسش")
    with pytest.raises(ContractValidationError):
        _pipeline(FakeLLMProvider(_answer(status="maybe")), _retrieved()).answer("پرسش")


def test_answered_without_citations_is_a_contract_violation() -> None:
    with pytest.raises(ContractValidationError):
        _pipeline(FakeLLMProvider(_answer(citations=[])), _retrieved()).answer("پرسش")


def test_llm_unanswerable_is_forced_to_deterministic_refusal() -> None:
    llm = FakeLLMProvider(_answer(status="unanswerable", answer="حدس", policy_notes=["x"]))
    response = _pipeline(llm, _retrieved()).answer("پرسش")
    assert (response.status, response.citations, response.policy_notes) == ("unanswerable", [], [])
    assert response.answer == REFUSAL_MESSAGE


def test_needs_clarification_passes_through() -> None:
    llm = FakeLLMProvider(_answer(status="needs_clarification", citations=[]))
    assert _pipeline(llm, _retrieved()).answer("پرسش").status == "needs_clarification"


def test_blank_query_and_invalid_top_k_are_rejected() -> None:
    pipeline = _pipeline(FakeLLMProvider(_answer()), _retrieved())
    with pytest.raises(ValueError):
        pipeline.answer(" \u200c ")
    with pytest.raises(ValueError):
        pipeline.answer("پرسش", top_k=0)


def test_query_response_contract_is_closed() -> None:
    meta = QueryMeta(top_score=0.5, model="m")
    with pytest.raises(ValidationError):
        QueryResponse.model_validate(
            {"query": "q", "status": "unanswerable", "answer": "a", "citations": [], "policy_notes": [],
             "meta": meta.model_dump(), "debug": True}
        )
    with pytest.raises(ValidationError):
        QueryResponse(
            query="q", status="unanswerable", answer="a", policy_notes=[], meta=meta,
            citations=[Citation(doc_id="d", source_file="f", section="s")],
        )
