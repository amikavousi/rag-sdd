"""Corpus-independent test doubles shared by the unit suite."""

from __future__ import annotations

import zlib
from typing import Any

from pydantic import BaseModel

from models.interfaces import BaseEmbeddingProvider, BaseLLMProvider
from rag.retrieval.bm25 import tokenize
from rag.schemas import AuthorityLevel, Chunk, DocumentMetadata, RetrievedChunk


class FakeEmbeddingProvider(BaseEmbeddingProvider):
    """Deterministic hashed bag-of-tokens embedding."""

    def __init__(self, dimension: int = 64) -> None:
        self.dimension = dimension
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in tokenize(text):
            vector[zlib.crc32(token.encode("utf-8")) % self.dimension] += 1.0
        return vector


class FakeLLMProvider(BaseLLMProvider):
    def __init__(self, response: dict[str, Any], model_name: str = "fake-llm") -> None:
        self._response = response
        self._model_name = model_name
        self.calls = 0

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate_json(self, system: str, prompt: str, schema: type[BaseModel]) -> dict[str, Any]:
        self.calls += 1
        return self._response


class StaticRetriever:
    def __init__(self, results: list[RetrievedChunk]) -> None:
        self._results = results

    def retrieve(self, canonical_query: str, top_k: int) -> list[RetrievedChunk]:
        return self._results[:top_k]


def make_metadata(
    doc_id: str = "DOC-1",
    source_file: str = "doc1.txt",
    authority_level: AuthorityLevel = "official_circular",
) -> DocumentMetadata:
    return DocumentMetadata(
        doc_id=doc_id,
        source_file=source_file,
        effective_date="1400/01/01",
        issuer="Issuer",
        authority_level=authority_level,
    )


def make_chunk(
    chunk_id: str,
    text: str,
    *,
    doc_id: str = "DOC-1",
    source_file: str = "doc1.txt",
    section: str = "ماده 1",
    authority_level: AuthorityLevel = "official_circular",
) -> Chunk:
    metadata = make_metadata(doc_id, source_file, authority_level)
    return Chunk(chunk_id=chunk_id, text=text, enriched_text=text, section=section, metadata=metadata)


def make_retrieved(chunk: Chunk, relevance: float = 0.9, rrf: float = 0.03) -> RetrievedChunk:
    return RetrievedChunk(chunk=chunk, rrf_score=rrf, relevance_score=relevance)
