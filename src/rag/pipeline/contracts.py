"""Closed JSON contract requested from the generation model."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from rag.schemas import QueryStatus


class LLMCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(description="doc_id copied exactly from a context chunk attribute.")
    section: str = Field(description="section copied exactly from the same context chunk.")


class GroundedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: QueryStatus = Field(description="answered | unanswerable | needs_clarification")
    answer: str = Field(description="Grounded regulatory answer in Persian.")
    citations: list[LLMCitation] = Field(description="Context chunks the answer relies on.")
    policy_notes: list[str] = Field(
        description="Persian compliance overlays, precedence decisions and warnings."
    )
