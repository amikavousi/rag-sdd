"""Segments standardized blocks into bounded ``Chunk`` units.

Text splitting is delegated entirely to ``langchain-text-splitters``; this module
only decides *what* is handed to the splitter:

* consecutive prose blocks sharing a section are joined into one unit;
* every table row is its own unit, kept intact while under ``max_chars``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.chunking.header import prepend_metadata_header
from rag.schemas import Chunk, NormalizedBlock, NormalizedDocument

CHUNK_SEPARATORS: Final[list[str]] = ["\n\n", "\n", "۔", ".", " "]


class DocumentChunker:
    def __init__(self, max_chars: int, overlap: int) -> None:
        if max_chars < 1 or not 0 <= overlap < max_chars:
            raise ValueError("Chunking requires max_chars >= 1 and 0 <= overlap < max_chars.")
        self._max_chars = max_chars
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_chars,
            chunk_overlap=overlap,
            separators=CHUNK_SEPARATORS,
            keep_separator="end",
            length_function=len,
        )

    def chunk(self, document: NormalizedDocument) -> list[Chunk]:
        metadata = document.metadata
        pieces = [
            (section, piece)
            for section, text in _group_into_units(document.blocks)
            for piece in self._split(text)
        ]
        return [
            Chunk(
                chunk_id=f"{metadata.source_file}#{index:04d}",
                text=piece,
                enriched_text=prepend_metadata_header(piece, metadata),
                section=section,
                metadata=metadata,
            )
            for index, (section, piece) in enumerate(pieces)
        ]

    def _split(self, text: str) -> list[str]:
        if len(text) <= self._max_chars:
            return [text]
        return [piece.strip() for piece in self._splitter.split_text(text) if piece.strip()]


def _group_into_units(blocks: Sequence[NormalizedBlock]) -> list[tuple[str, str]]:
    """Return ``(section, text)`` units ready for splitting."""
    units: list[tuple[str, list[str], bool]] = []
    for block in blocks:
        mergeable = block.kind != "table_row"
        previous = units[-1] if units else None
        if mergeable and previous is not None and previous[2] and previous[0] == block.section:
            previous[1].append(block.text)
        else:
            units.append((block.section, [block.text], mergeable))
    return [(section, "\n\n".join(texts)) for section, texts, _ in units]
