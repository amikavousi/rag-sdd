"""PDF strategy placeholder (registered, intentionally unimplemented in v1.0)."""

from __future__ import annotations

from pathlib import Path

from rag.schemas import Block


def parse_pdf(file_path: Path) -> list[Block]:
    """TODO(v1.x): native/scanned PDF extraction (layout reconstruction + OCR).

    Out of scope for v1.0 (see SPEC §1). The dispatcher skips PDFs with a warning
    during batch ingestion instead of failing the whole corpus.
    """
    raise NotImplementedError(f"TODO: PDF ingestion is not implemented in v1.0 ({file_path.name}).")
