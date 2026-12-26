"""DOCX strategy: body paragraphs and tables in document order, plus native footnotes.

* Data tables (>= 2 rows and >= 2 columns) yield column-keyed row blocks keyed by
  the first row.
* Layout tables (single row or single column, e.g. letterheads and call-out
  boxes) yield one text block per cell paragraph.
* Native Word footnote references are rendered as inline ``[n]`` markers and the
  footnote bodies as footnote blocks, so they flow through the same generic
  resolution as plain-text footnotes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

from docx import Document
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml.ns import qn
from lxml import etree

from rag.errors import DocumentParseError
from rag.ingestion.blocks import footnote_block, table_row_block, text_block
from rag.schemas import Block

_PARAGRAPH: Final[str] = qn("w:p")
_TABLE: Final[str] = qn("w:tbl")
_ROW: Final[str] = qn("w:tr")
_CELL: Final[str] = qn("w:tc")
_RUN: Final[str] = qn("w:r")
_TEXT: Final[str] = qn("w:t")
_FOOTNOTE: Final[str] = qn("w:footnote")
_FOOTNOTE_REFERENCE: Final[str] = qn("w:footnoteReference")
_ID: Final[str] = qn("w:id")
_TYPE: Final[str] = qn("w:type")
_RUN_SPECIAL_CHARS: Final[dict[str, str]] = {qn("w:tab"): "\t", qn("w:br"): "\n", qn("w:cr"): "\n"}
_SEPARATOR_FOOTNOTE_TYPES: Final[frozenset[str]] = frozenset(
    {"separator", "continuationSeparator", "continuationNotice"}
)
_SAFE_XML_PARSER: Final[etree.XMLParser] = etree.XMLParser(resolve_entities=False, no_network=True)


def parse_docx(file_path: Path) -> list[Block]:
    try:
        document = Document(str(file_path))
    except Exception as exc:  # noqa: BLE001 - python-docx raises heterogeneous zip/xml/key errors
        raise DocumentParseError(f"Cannot open DOCX file {file_path.name}: {exc}") from exc
    blocks: list[Block] = []
    for element in document.element.body.iterchildren():
        if element.tag == _PARAGRAPH:
            blocks.extend(_paragraph_blocks(element))
        elif element.tag == _TABLE:
            blocks.extend(_table_blocks(element))
    blocks.extend(_native_footnote_blocks(document))
    return blocks


def _paragraph_text(paragraph: Any) -> str:
    parts: list[str] = []
    for run in paragraph.iter(_RUN):
        for child in run:
            if child.tag == _TEXT:
                parts.append(child.text or "")
            elif child.tag == _FOOTNOTE_REFERENCE:
                parts.append(f"[{child.get(_ID)}]")
            elif child.tag in _RUN_SPECIAL_CHARS:
                parts.append(_RUN_SPECIAL_CHARS[child.tag])
    return "".join(parts).strip()


def _paragraph_blocks(paragraph: Any) -> list[Block]:
    text = _paragraph_text(paragraph)
    return [text_block(text)] if text else []


def _cell_paragraph_texts(cell: Any) -> list[str]:
    return [text for paragraph in cell.findall(_PARAGRAPH) if (text := _paragraph_text(paragraph))]


def _table_blocks(table: Any) -> list[Block]:
    cells_by_row = [row.findall(_CELL) for row in table.findall(_ROW)]
    rows = [[" ".join(_cell_paragraph_texts(cell)) for cell in cells] for cells in cells_by_row]
    content_rows = [row for row in rows if any(row)]
    if not content_rows:
        return []
    if len(content_rows) < 2 or max(len(row) for row in content_rows) < 2:
        return [
            text_block(text)
            for cells in cells_by_row
            for cell in cells
            for text in _cell_paragraph_texts(cell)
        ]
    header, *records = content_rows
    return [block for record in records if (block := table_row_block(header, record)) is not None]


def _native_footnote_blocks(document: Any) -> list[Block]:
    try:
        part = document.part.part_related_by(RELATIONSHIP_TYPE.FOOTNOTES)
    except KeyError:
        return []
    root = etree.fromstring(part.blob, parser=_SAFE_XML_PARSER)
    blocks: list[Block] = []
    for footnote in root.iter(_FOOTNOTE):
        if footnote.get(_TYPE) in _SEPARATOR_FOOTNOTE_TYPES:
            continue
        text = " ".join(_cell_paragraph_texts(footnote))
        if text:
            blocks.append(footnote_block(str(footnote.get(_ID)), text))
    return blocks
