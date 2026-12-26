"""Contextual metadata header prepended to every chunk."""

from __future__ import annotations

from rag.schemas import DocumentMetadata


def prepend_metadata_header(text: str, metadata: DocumentMetadata) -> str:
    """``"[doc=<id> | date=<yyyy/mm/dd> | issuer=<issuer> | authority=<tier>] <chunk text>"``."""
    header = (
        f"[doc={metadata.doc_id} | date={metadata.effective_date} | "
        f"issuer={metadata.issuer} | authority={metadata.authority_level}]"
    )
    return f"{header} {text}"
