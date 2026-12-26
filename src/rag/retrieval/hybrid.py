"""Hybrid retriever: BM25 + dense vector rankings fused via authority-weighted RRF.

``rrf_score`` drives the ranking; ``relevance_score`` is the absolute dense
cosine similarity clipped to ``[0, 1]`` and feeds the pipeline threshold gate.
"""

from __future__ import annotations

from typing import Final

from rag.errors import IndexNotReadyError
from rag.preprocessing.standardizer import DEFAULT_SECTION
from rag.retrieval.bm25 import BM25Index
from rag.retrieval.fusion import (
    PREAMBLE_SECTION_WEIGHT,
    apply_authority_weights,
    apply_cross_reference_boost,
    apply_document_diversity,
    extract_cross_references,
    reciprocal_rank_fusion,
)
from rag.schemas import Chunk, RetrievedChunk
from rag.vectorize.service import VectorizeService

CANDIDATE_POOL_FACTOR: Final[int] = 6


class HybridRetriever:
    def __init__(self, vectorize: VectorizeService) -> None:
        self._vectorize = vectorize
        self._lexical: BM25Index | None = None
        self._chunks_by_id: dict[str, Chunk] = {}
        self._references_by_chunk: dict[str, tuple[str, ...]] = {}

    def refresh(self) -> None:
        """Rebuild the lexical index and cross-reference map from the vector index chunks."""
        chunks = self._vectorize.chunks
        self._chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
        self._lexical = BM25Index([(c.chunk_id, c.enriched_text) for c in chunks]) if chunks else None
        self._references_by_chunk = extract_cross_references(chunks)

    def retrieve(self, canonical_query: str, top_k: int) -> list[RetrievedChunk]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        lexical, chunks_by_id = self._lexical, self._chunks_by_id
        if lexical is None:
            raise IndexNotReadyError("Retrieval index is empty; run ingestion first.")
        pool = top_k * CANDIDATE_POOL_FACTOR
        lexical_hits = lexical.search(canonical_query, pool)
        dense_hits = self._vectorize.search(canonical_query, pool)
        fused = reciprocal_rank_fusion(
            [[chunk_id for chunk_id, _ in lexical_hits], [chunk_id for chunk_id, _ in dense_hits]]
        )
        weighted = apply_authority_weights(
            fused,
            {cid: chunks_by_id[cid].metadata.authority_level for cid in fused if cid in chunks_by_id},
        )
        preamble_ids = frozenset(
            cid for cid in weighted if chunks_by_id[cid].section == DEFAULT_SECTION
        )
        for cid in preamble_ids:
            weighted[cid] *= PREAMBLE_SECTION_WEIGHT
        doc_by_id = {cid: chunks_by_id[cid].metadata.doc_id for cid in weighted}
        diversified = apply_document_diversity(weighted, doc_by_id)
        final_scores = apply_cross_reference_boost(
            diversified, top_k, doc_by_id, self._references_by_chunk, preamble_ids
        )
        dense_scores = dict(dense_hits)
        ranked = sorted(final_scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        return [
            RetrievedChunk(
                chunk=chunks_by_id[chunk_id],
                rrf_score=score,
                relevance_score=_clip_unit(dense_scores.get(chunk_id, 0.0)),
            )
            for chunk_id, score in ranked
        ]


def _clip_unit(value: float) -> float:
    return min(max(value, 0.0), 1.0)
