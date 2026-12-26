"""Plain-text strategy: blank-line separated blocks plus ``[n]`` footnote definitions."""

from __future__ import annotations

from pathlib import Path

from rag.errors import DocumentParseError
from rag.ingestion.blocks import footnote_block, match_footnote_definition, paragraph_block
from rag.schemas import Block


def parse_txt(file_path: Path) -> list[Block]:
    try:
        text = file_path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise DocumentParseError(f"Cannot read text file {file_path.name}: {exc}") from exc
    return _split_into_blocks(text.splitlines())


def _split_into_blocks(lines: list[str]) -> list[Block]:
    blocks: list[Block] = []
    buffer: list[str] = []
    footnote_key: str | None = None
    for line in lines:
        stripped = line.strip()
        definition = match_footnote_definition(stripped) if stripped else None
        if stripped and definition is None:
            buffer.append(stripped)
            continue
        _flush(blocks, buffer, footnote_key)
        buffer, footnote_key = [], None
        if definition is not None:
            footnote_key, body = definition
            buffer = [body]
    _flush(blocks, buffer, footnote_key)
    return blocks


def _flush(blocks: list[Block], buffer: list[str], footnote_key: str | None) -> None:
    if not buffer:
        return
    text = "\n".join(buffer)
    blocks.append(footnote_block(footnote_key, text) if footnote_key else paragraph_block(text))
