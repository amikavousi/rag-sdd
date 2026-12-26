"""CSV strategy: first row is the header; every record becomes a column-keyed row block."""

from __future__ import annotations

import csv
from pathlib import Path

from rag.errors import DocumentParseError
from rag.ingestion.blocks import table_row_block
from rag.schemas import Block


def parse_csv(file_path: Path) -> list[Block]:
    try:
        with file_path.open(encoding="utf-8-sig", newline="") as handle:
            rows = [row for row in csv.reader(handle) if any(cell.strip() for cell in row)]
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise DocumentParseError(f"Cannot parse CSV file {file_path.name}: {exc}") from exc
    if not rows:
        return []
    header, *records = rows
    return [block for record in records if (block := table_row_block(header, record)) is not None]
