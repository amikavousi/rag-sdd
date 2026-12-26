"""Pre-LLM relevance gate and post-LLM schema/citation-whitelist gates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import ValidationError

from rag.errors import ContractValidationError
from rag.pipeline.contracts import GroundedAnswer, LLMCitation
from rag.preprocessing.normalizer import normalize_persian_text
from rag.schemas import Citation, RetrievedChunk


def top_relevance(retrieved: Sequence[RetrievedChunk]) -> float:
    return max((item.relevance_score for item in retrieved), default=0.0)


def passes_relevance_gate(retrieved: Sequence[RetrievedChunk], threshold: float) -> bool:
    """Pre-LLM gate: at least one retrieved chunk must reach the relevance floor."""
    return bool(retrieved) and top_relevance(retrieved) >= threshold


def parse_grounded_answer(raw: Mapping[str, Any]) -> GroundedAnswer:
    """Post-LLM gate #1: closed-schema validation (``extra="forbid"``)."""
    try:
        return GroundedAnswer.model_validate(raw)
    except ValidationError as exc:
        raise ContractValidationError(f"LLM output violates the closed JSON contract: {exc}") from exc


def enforce_citation_whitelist(
    citations: Sequence[LLMCitation], retrieved: Sequence[RetrievedChunk]
) -> list[Citation]:
    """Post-LLM gate #2: every cited ``doc_id`` must belong to the retrieved chunk set.

    ``source_file`` is taken from the retrieved chunk (never from the LLM); an
    empty section falls back to the best-ranked chunk of that document.
    """
    best_chunk_by_doc: dict[str, RetrievedChunk] = {}
    for item in retrieved:
        best_chunk_by_doc.setdefault(item.chunk.metadata.doc_id, item)
    verified: list[Citation] = []
    seen: set[tuple[str, str]] = set()
    for citation in citations:
        doc_id = normalize_persian_text(citation.doc_id)
        source = best_chunk_by_doc.get(doc_id)
        if source is None:
            raise ContractValidationError(f"Cited doc_id {citation.doc_id!r} is not in the retrieved context.")
        section = normalize_persian_text(citation.section) or source.chunk.section
        if (doc_id, section) in seen:
            continue
        seen.add((doc_id, section))
        verified.append(Citation(doc_id=doc_id, source_file=source.chunk.metadata.source_file, section=section))
    return verified
