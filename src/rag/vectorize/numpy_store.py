"""Local NumPy vector store: L2-normalized matrix persisted as ``vectors.npy`` + ``chunks.json``.

TODO(scale): a ``QdrantVectorStore`` (or pgvector) adapter implementing the same
``BaseVectorStore`` protocol replaces this store for multi-million-chunk corpora.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Final

import numpy as np
import numpy.typing as npt

from rag.errors import DimensionMismatchError, IndexNotReadyError
from rag.schemas import Chunk

VECTORS_FILE: Final[str] = "vectors.npy"
CHUNKS_FILE: Final[str] = "chunks.json"
_EPSILON: Final[float] = 1e-12

type FloatMatrix = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class _IndexSnapshot:
    """Immutable index state, swapped atomically on save/load."""

    chunks: tuple[Chunk, ...]
    chunk_ids: tuple[str, ...]
    matrix: FloatMatrix


class NumpyVectorStore:
    def __init__(self, persist_dir: Path) -> None:
        self._persist_dir = persist_dir
        self._snapshot: _IndexSnapshot | None = None

    @property
    def size(self) -> int:
        return len(self._snapshot.chunks) if self._snapshot else 0

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        return self._snapshot.chunks if self._snapshot else ()

    def save(self, chunks: Sequence[Chunk], vectors: npt.ArrayLike) -> None:
        snapshot = _build_snapshot(tuple(chunks), np.asarray(vectors, dtype=np.float32))
        self._persist_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_bytes(self._persist_dir / VECTORS_FILE, lambda handle: np.save(handle, snapshot.matrix))
        payload = json.dumps([chunk.model_dump(mode="json") for chunk in snapshot.chunks], ensure_ascii=False)
        _atomic_write_bytes(self._persist_dir / CHUNKS_FILE, lambda handle: handle.write(payload.encode("utf-8")))
        self._snapshot = snapshot

    def load(self) -> bool:
        vectors_path = self._persist_dir / VECTORS_FILE
        chunks_path = self._persist_dir / CHUNKS_FILE
        if not (vectors_path.is_file() and chunks_path.is_file()):
            return False
        matrix = np.load(vectors_path, allow_pickle=False)
        records = json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks = tuple(Chunk.model_validate(record) for record in records)
        self._snapshot = _build_snapshot(chunks, np.asarray(matrix, dtype=np.float32))
        return True

    def search(self, query_vector: npt.ArrayLike, top_k: int) -> list[tuple[str, float]]:
        snapshot = self._snapshot
        if snapshot is None or not snapshot.chunks:
            raise IndexNotReadyError("Vector index is empty; run ingestion first.")
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if query.shape[0] != snapshot.matrix.shape[1]:
            raise DimensionMismatchError(
                f"Query vector has dimension {query.shape[0]}, index expects {snapshot.matrix.shape[1]}."
            )
        scores = snapshot.matrix @ (query / max(float(np.linalg.norm(query)), _EPSILON))
        top_indices = np.argsort(-scores, kind="stable")[: max(top_k, 0)]
        return [(snapshot.chunk_ids[i], float(scores[i])) for i in top_indices]


def _build_snapshot(chunks: tuple[Chunk, ...], matrix: FloatMatrix) -> _IndexSnapshot:
    if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
        raise DimensionMismatchError(
            f"Vector matrix shape {matrix.shape} does not match {len(chunks)} chunks."
        )
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    normalized = (matrix / np.maximum(norms, _EPSILON)).astype(np.float32)
    return _IndexSnapshot(chunks=chunks, chunk_ids=tuple(c.chunk_id for c in chunks), matrix=normalized)


def _atomic_write_bytes(target: Path, write: Callable[[BinaryIO], object]) -> None:
    temporary = target.with_name(f"{target.name}.tmp")
    with temporary.open("wb") as handle:
        write(handle)
    os.replace(temporary, target)
