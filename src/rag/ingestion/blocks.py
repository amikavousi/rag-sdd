"""Shared raw-block builders used by every format strategy.

Builds blocks only: no character normalization and no chunk splitting.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from itertools import zip_longest
from typing import Final

from rag.schemas import Block

# "[n] definition text" at the start of a line/paragraph (Latin, Persian or Arabic digits).
_FOOTNOTE_DEFINITION: Final[re.Pattern[str]] = re.compile(
    r"^\s*\[(?P<key>[0-9۰-۹٠-٩]+)\]\s*(?P<body>\S.*)$", re.DOTALL
)
_WHITESPACE_RUN: Final[re.Pattern[str]] = re.compile(r"\s+")


def match_footnote_definition(text: str) -> tuple[str, str] | None:
    """Return ``(marker, body)`` when ``text`` is a footnote definition."""
    match = _FOOTNOTE_DEFINITION.match(text)
    return (match["key"], match["body"].strip()) if match else None


def paragraph_block(text: str) -> Block:
    return Block(kind="paragraph", text=text)


def footnote_block(key: str, text: str) -> Block:
    return Block(kind="footnote", text=text, key=key)


def text_block(text: str) -> Block:
    """Classify a standalone text unit as a footnote definition or a paragraph."""
    definition = match_footnote_definition(text)
    return footnote_block(*definition) if definition else paragraph_block(text)


def render_row(header: Sequence[str], values: Sequence[str]) -> str:
    """Render a column-keyed row as ``"col_1: val_1 | col_2: val_2"`` (empty cells skipped)."""
    pairs = _column_pairs(header, values)
    return " | ".join(f"{column}: {value}" for column, value in pairs if value)


def table_row_block(header: Sequence[str], values: Sequence[str]) -> Block | None:
    """Build a column-keyed ``table_row`` block; ``None`` for rows without content."""
    pairs = _column_pairs(header, values)
    if not any(value for _, value in pairs):
        return None
    first_column, first_value = pairs[0]
    key = f"{first_column}: {first_value}" if first_value else first_column
    return Block(kind="table_row", text=render_row(header, values), key=key)


def _column_pairs(header: Sequence[str], values: Sequence[str]) -> list[tuple[str, str]]:
    return [
        (_clean_cell(column) or f"col_{index}", _clean_cell(value))
        for index, (column, value) in enumerate(zip_longest(header, values, fillvalue=""), start=1)
    ]


def _clean_cell(text: str) -> str:
    return _WHITESPACE_RUN.sub(" ", text).strip()
