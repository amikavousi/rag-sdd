"""Preprocessing entry points: ``RawDocument -> NormalizedDocument`` and query canonicalization."""

from __future__ import annotations

from rag.preprocessing.footnotes import resolve_inline_footnotes
from rag.preprocessing.normalizer import canonicalize_query, normalize_persian_text
from rag.preprocessing.standardizer import standardize_document_blocks
from rag.schemas import Block, DocumentMetadata, NormalizedDocument, RawDocument

__all__ = ["canonicalize_query", "preprocess_document"]


def preprocess_document(raw: RawDocument) -> NormalizedDocument:
    """Canonicalize characters, resolve footnotes, then standardize blocks."""
    blocks = [_normalize_block(block) for block in raw.blocks]
    return NormalizedDocument(
        metadata=_normalize_metadata(raw.metadata),
        blocks=standardize_document_blocks(resolve_inline_footnotes(blocks)),
    )


def _normalize_block(block: Block) -> Block:
    return block.model_copy(
        update={"text": normalize_persian_text(block.text), "key": normalize_persian_text(block.key)}
    )


def _normalize_metadata(metadata: DocumentMetadata) -> DocumentMetadata:
    # source_file is a filesystem reference and is intentionally left untouched.
    return metadata.model_copy(
        update={
            "doc_id": normalize_persian_text(metadata.doc_id),
            "effective_date": normalize_persian_text(metadata.effective_date),
            "issuer": normalize_persian_text(metadata.issuer),
        }
    )
