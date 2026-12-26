from __future__ import annotations

from pathlib import Path

import pytest

from rag.errors import DimensionMismatchError, IndexNotReadyError
from rag.vectorize.numpy_store import CHUNKS_FILE, VECTORS_FILE, NumpyVectorStore
from rag.vectorize.service import VectorizeService

from tests.unit.fakes import FakeEmbeddingProvider, make_chunk


def test_store_roundtrip_and_cosine_search(tmp_path: Path) -> None:
    chunks = [make_chunk("a", "a"), make_chunk("b", "b"), make_chunk("c", "c")]
    store = NumpyVectorStore(tmp_path)
    store.save(chunks, [[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    assert (tmp_path / VECTORS_FILE).is_file() and (tmp_path / CHUNKS_FILE).is_file()

    reloaded = NumpyVectorStore(tmp_path)
    assert reloaded.load() is True
    assert reloaded.size == 3
    results = reloaded.search([0.0, 5.0], top_k=2)
    assert [chunk_id for chunk_id, _ in results] == ["b", "c"]
    assert results[0][1] == pytest.approx(1.0)
    assert results[1][1] == pytest.approx(2**-0.5)
    assert reloaded.chunks[0] == chunks[0]


def test_store_errors(tmp_path: Path) -> None:
    store = NumpyVectorStore(tmp_path)
    assert store.load() is False
    with pytest.raises(IndexNotReadyError):
        store.search([1.0, 0.0], top_k=1)
    with pytest.raises(DimensionMismatchError):
        store.save([make_chunk("a", "a")], [[1.0, 0.0], [0.0, 1.0]])
    store.save([make_chunk("a", "a")], [[1.0, 0.0]])
    with pytest.raises(DimensionMismatchError):
        store.search([1.0, 0.0, 0.0], top_k=1)


def test_service_indexes_and_searches_with_embedder(tmp_path: Path) -> None:
    embedder = FakeEmbeddingProvider()
    service = VectorizeService(embedder, NumpyVectorStore(tmp_path))
    with pytest.raises(IndexNotReadyError):
        service.search("query", top_k=1)
    assert embedder.calls == 0  # no provider call before the index exists

    chunks = [make_chunk("x", "alpha beta"), make_chunk("y", "gamma delta")]
    assert service.index(chunks) == 2
    results = service.search("gamma delta", top_k=2)
    assert results[0][0] == "y"
    assert results[0][1] == pytest.approx(1.0)


def test_service_rejects_inconsistent_embeddings(tmp_path: Path) -> None:
    class RaggedEmbedder(FakeEmbeddingProvider):
        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0], [1.0]][: len(texts)]

    service = VectorizeService(RaggedEmbedder(), NumpyVectorStore(tmp_path))
    with pytest.raises(DimensionMismatchError):
        service.index([make_chunk("a", "a"), make_chunk("b", "b")])
