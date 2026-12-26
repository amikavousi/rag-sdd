"""Query orchestration: canonicalize -> retrieve -> threshold gate -> generate -> contract gates."""

from __future__ import annotations

from typing import Final, Protocol

from pydantic import ValidationError

from models.interfaces import BaseLLMProvider
from rag.config import RagSettings
from rag.errors import ContractValidationError
from rag.pipeline.contracts import GroundedAnswer
from rag.pipeline.gates import (
    enforce_citation_whitelist,
    parse_grounded_answer,
    passes_relevance_gate,
    top_relevance,
)
from rag.pipeline.prompts import SYSTEM_PROMPT, build_user_prompt
from rag.preprocessing.normalizer import canonicalize_query
from rag.schemas import Citation, QueryMeta, QueryResponse, RetrievedChunk

REFUSAL_MESSAGE: Final[str] = "اطلاعات لازم برای پاسخ به این پرسش در اسناد مقرراتی نمایه‌شده وجود ندارد."


class Retriever(Protocol):
    def retrieve(self, canonical_query: str, top_k: int) -> list[RetrievedChunk]: ...


class QueryPipeline:
    def __init__(self, retriever: Retriever, llm: BaseLLMProvider, settings: RagSettings) -> None:
        self._retriever = retriever
        self._llm = llm
        self._settings = settings

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Canonicalize ``query`` and return the hybrid top-k chunks."""
        return self._retriever.retrieve(self._canonicalize(query), self._resolve_top_k(top_k))

    def answer(self, query: str, top_k: int | None = None) -> QueryResponse:
        canonical = self._canonicalize(query)
        retrieved = self._retriever.retrieve(canonical, self._resolve_top_k(top_k))
        top_score = top_relevance(retrieved)
        if not passes_relevance_gate(retrieved, self._settings.rag_min_score_threshold):
            return self._refusal(query, top_score)
        raw = self._llm.generate_json(SYSTEM_PROMPT, build_user_prompt(canonical, retrieved), GroundedAnswer)
        grounded = parse_grounded_answer(raw)
        if grounded.status == "unanswerable":
            return self._refusal(query, top_score)
        citations = enforce_citation_whitelist(grounded.citations, retrieved)
        return self._build_response(query, grounded, citations, top_score)

    def _canonicalize(self, query: str) -> str:
        canonical = canonicalize_query(query)
        if not canonical:
            raise ValueError("Query must not be blank.")
        return canonical

    def _resolve_top_k(self, top_k: int | None) -> int:
        resolved = self._settings.rag_top_k if top_k is None else top_k
        if resolved < 1:
            raise ValueError("top_k must be >= 1.")
        return resolved

    def _refusal(self, query: str, top_score: float) -> QueryResponse:
        """Deterministic refusal: ``status="unanswerable"``, ``citations=[]``."""
        return QueryResponse(
            query=query,
            status="unanswerable",
            answer=REFUSAL_MESSAGE,
            citations=[],
            policy_notes=[],
            meta=self._meta(top_score),
        )

    def _build_response(
        self, query: str, grounded: GroundedAnswer, citations: list[Citation], top_score: float
    ) -> QueryResponse:
        try:
            return QueryResponse(
                query=query,
                status=grounded.status,
                answer=grounded.answer.strip(),
                citations=citations,
                policy_notes=[note.strip() for note in grounded.policy_notes if note.strip()],
                meta=self._meta(top_score),
            )
        except ValidationError as exc:
            raise ContractValidationError(f"Response violates the QueryResponse contract: {exc}") from exc

    def _meta(self, top_score: float) -> QueryMeta:
        return QueryMeta(top_score=round(top_score, 4), model=self._llm.model_name)
