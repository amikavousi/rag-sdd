"""Domain entities and closed response contracts of the RAG engine."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

AuthorityLevel = Literal[
    "official_amendment",
    "official_circular",
    "internal_directive",
    "tabular_schedule",
    "informal_note",
]
BlockKind = Literal["paragraph", "table_row", "footnote"]
QueryStatus = Literal["answered", "unanswerable", "needs_clarification"]


class _Entity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- documents
class DocumentMetadata(_Entity):
    doc_id: str
    source_file: str
    effective_date: str
    issuer: str
    authority_level: AuthorityLevel


class Block(_Entity):
    """Raw structural block extracted by ingestion.

    ``key`` carries the row key for ``table_row`` blocks and the marker number
    for ``footnote`` blocks; it is empty for paragraphs.
    """

    kind: BlockKind
    text: str
    key: str = ""


class RawDocument(_Entity):
    metadata: DocumentMetadata
    blocks: list[Block]


class NormalizedBlock(_Entity):
    kind: BlockKind
    text: str
    section: str


class NormalizedDocument(_Entity):
    metadata: DocumentMetadata
    blocks: list[NormalizedBlock]


# --------------------------------------------------------------------------- index
class Chunk(_Entity):
    chunk_id: str
    text: str
    enriched_text: str
    section: str
    metadata: DocumentMetadata


class RetrievedChunk(_Entity):
    chunk: Chunk
    rrf_score: float = Field(ge=0.0)
    relevance_score: float = Field(ge=0.0, le=1.0)


class IngestReport(_Entity):
    documents_loaded: int = Field(ge=0)
    chunks_indexed: int = Field(ge=0)
    status: Literal["ready"] = "ready"


# --------------------------------------------------------------------------- response
class Citation(_Entity):
    doc_id: str
    source_file: str
    section: str


class QueryMeta(_Entity):
    top_score: float
    model: str


class QueryResponse(_Entity):
    query: str
    status: QueryStatus
    answer: str
    citations: list[Citation]
    policy_notes: list[str]
    meta: QueryMeta

    @model_validator(mode="after")
    def _enforce_citation_invariants(self) -> Self:
        if self.status == "answered" and not self.citations:
            raise ValueError("An 'answered' response must carry at least one verified citation.")
        if self.status == "unanswerable" and self.citations:
            raise ValueError("An 'unanswerable' response must not carry citations.")
        return self
