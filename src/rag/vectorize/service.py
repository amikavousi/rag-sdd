"""Vectorize service: embeds chunks via ``BaseEmbeddingProvider`` and searches a vector store.

Must not import BM25, parsers or LLM logic.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
import numpy.typing as npt

from models.interfaces import BaseEmbeddingProvider
from rag.errors import DimensionMismatchError, IndexNotReadyError
from rag.schemas import Chunk
from rag.vectorize.config import VectorizeSettings, get_vectorize_settings
from rag.vectorize.numpy_store import NumpyVectorStore


class BaseVectorStore(Protocol):
    """Persistence + similarity-search port (NumPy today; Qdrant/pgvector TODO)."""

    @property
    def size(self) -> int: ...

    @property
    def chunks(self) -> tuple[Chunk, ...]: ...

    def save(self, chunks: Sequence[Chunk], vectors: npt.ArrayLike) -> None: ...

    def load(self) -> bool: ...

    def search(self, query_vector: npt.ArrayLike, top_k: int) -> list[tuple[str, float]]: ...


class VectorizeService:
    def __init__(self, embedder: BaseEmbeddingProvider, store: BaseVectorStore) -> None:
        self._embedder = embedder
        self._store = store

    @property
    def size(self) -> int:
        return self._store.size

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        return self._store.chunks

    def load(self) -> bool:
        """Load a persisted index; ``False`` when none exists."""
        return self._store.load()

    def index(self, chunks: Sequence[Chunk]) -> int:
        """Embed and persist ``chunks``; returns the number of indexed chunks."""
        if not chunks:
            raise ValueError("Cannot build a vector index from zero chunks.")
        vectors = self._embedder.embed([chunk.enriched_text for chunk in chunks])
        if len(vectors) != len(chunks):
            raise DimensionMismatchError(f"Embedder returned {len(vectors)} vectors for {len(chunks)} chunks.")
        try:
            matrix = np.asarray(vectors, dtype=np.float32)
        except ValueError as exc:
            raise DimensionMismatchError(f"Embedder returned vectors of inconsistent dimension: {exc}") from exc
        self._store.save(chunks, matrix)
        return len(chunks)

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        """Return ``[(chunk_id, cosine_similarity), ...]`` best-first."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if self._store.size == 0:
            raise IndexNotReadyError("Vector index is empty; run ingestion first.")
        query_vectors = self._embedder.embed([query])
        if len(query_vectors) != 1:
            raise DimensionMismatchError("Embedder must return exactly one vector for a query.")
        return self._store.search(query_vectors[0], top_k)


def create_vectorize_service(
    embedder: BaseEmbeddingProvider, settings: VectorizeSettings | None = None
) -> VectorizeService:
    resolved = settings or get_vectorize_settings()
    return VectorizeService(embedder, NumpyVectorStore(resolved.vectorize_persist_dir))
