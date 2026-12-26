"""Reciprocal Rank Fusion with authority weighting, document diversity and cross-reference expansion."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final

from rag.schemas import AuthorityLevel, Chunk

RRF_K: Final[int] = 60

# Generic tier multipliers: official amendments/directives outrank informal notes.
AUTHORITY_WEIGHTS: Final[Mapping[AuthorityLevel, float]] = MappingProxyType(
    {
        "official_amendment": 1.10,
        "internal_directive": 1.05,
        "official_circular": 1.00,
        "tabular_schedule": 1.00,
        "informal_note": 0.75,
    }
)

# Diminishing returns per document: preserves 2-clause lookups while curbing 3rd/4th-chunk crowding.
DOCUMENT_REPEAT_WEIGHTS: Final[tuple[float, ...]] = (1.0, 0.95, 0.80, 0.65)
PREAMBLE_SECTION_WEIGHT: Final[float] = 0.85
CROSS_REFERENCE_WEIGHT: Final[float] = 0.30
_MIN_CROSS_REF_ID_LEN: Final[int] = 3


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> dict[str, float]:
    """``score(d) = Σ_lists 1 / (k + rank_list(d))`` with 1-based ranks."""
    fused: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            fused[item_id] += 1.0 / (k + rank)
    return dict(fused)


def apply_authority_weights(
    scores: Mapping[str, float], authority_by_id: Mapping[str, AuthorityLevel]
) -> dict[str, float]:
    """Multiply each fused score by its document's authority-tier weight."""
    return {
        item_id: score * AUTHORITY_WEIGHTS[authority_by_id[item_id]]
        for item_id, score in scores.items()
        if item_id in authority_by_id
    }


def apply_document_diversity(
    scores: Mapping[str, float], doc_by_id: Mapping[str, str]
) -> dict[str, float]:
    """Apply smooth per-document diminishing returns so one document does not crowd out others."""
    seen_per_doc: dict[str, int] = defaultdict(int)
    adjusted: dict[str, float] = {}
    for chunk_id, score in sorted(scores.items(), key=lambda item: (-item[1], item[0])):
        doc_id = doc_by_id[chunk_id]
        occurrence = seen_per_doc[doc_id]
        seen_per_doc[doc_id] = occurrence + 1
        multiplier = DOCUMENT_REPEAT_WEIGHTS[min(occurrence, len(DOCUMENT_REPEAT_WEIGHTS) - 1)]
        adjusted[chunk_id] = score * multiplier
    return adjusted


def extract_cross_references(chunks: Sequence[Chunk]) -> dict[str, tuple[str, ...]]:
    """Build a generic chunk -> cited-doc_ids map by matching indexed ``doc_id`` values in chunk text."""
    doc_ids = sorted(
        {c.metadata.doc_id for c in chunks if len(c.metadata.doc_id) >= _MIN_CROSS_REF_ID_LEN},
        key=len,
        reverse=True,
    )
    if len(doc_ids) < 2:
        return {}
    pattern = re.compile(rf"(?<![^\W_])(?:{'|'.join(re.escape(doc_id) for doc_id in doc_ids)})(?![^\W_])")
    references: dict[str, tuple[str, ...]] = {}
    for chunk in chunks:
        own = chunk.metadata.doc_id
        cited = tuple(dict.fromkeys(match for match in pattern.findall(chunk.text) if match != own))
        if cited:
            references[chunk.chunk_id] = cited
    return references


def apply_cross_reference_boost(
    scores: Mapping[str, float],
    top_k: int,
    doc_by_id: Mapping[str, str],
    references_by_chunk: Mapping[str, Sequence[str]],
    preamble_ids: frozenset[str] = frozenset(),
) -> dict[str, float]:
    """Boost the single best candidate chunk of any doc explicitly cited by the provisional top-k."""
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    provisional = [chunk_id for chunk_id, _ in ordered[:top_k]]
    present_docs = {doc_by_id[chunk_id] for chunk_id in provisional}

    best_citing_rank: dict[str, int] = {}
    for rank, chunk_id in enumerate(provisional, start=1):
        for target_doc in references_by_chunk.get(chunk_id, ()):
            if target_doc not in present_docs and target_doc not in best_citing_rank:
                best_citing_rank[target_doc] = rank

    if not best_citing_rank:
        return dict(scores)

    boosted = dict(scores)
    for target_doc, citing_rank in best_citing_rank.items():
        candidates = [cid for cid, _ in ordered if doc_by_id[cid] == target_doc]
        substantive = [cid for cid in candidates if cid not in preamble_ids]
        chosen = (substantive or candidates)[0] if candidates else None
        if chosen is not None:
            boosted[chosen] += CROSS_REFERENCE_WEIGHT / (RRF_K + citing_rank)
    return boosted
