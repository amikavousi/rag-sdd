"""Generic block standardization: decoration cleanup and section labelling.

Section labels are derived from general Persian legal-structure markers
(article / proviso / clause / chapter / question numbering) and short
colon-terminated headings. No document-specific layout is assumed.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Final

from rag.preprocessing.footnotes import FOOTNOTE_LABEL
from rag.schemas import Block, NormalizedBlock

DEFAULT_SECTION: Final[str] = "مقدمه"
HEADING_MAX_CHARS: Final[int] = 80

_DECORATION: Final[str] = r"^[\s▪•●◦■□◆►\-–—*·]*"
_CHAPTER_PATTERN: Final[re.Pattern[str]] = re.compile(_DECORATION + r"(?P<label>فصل\s+[^\s:：\-–—]+)")
_MARKER_PATTERN: Final[re.Pattern[str]] = re.compile(
    _DECORATION
    + r"(?P<label>"
    r"تبصره\s*\d+(?:\s*(?:ماده|بند)\s*\d+)?"
    r"|(?:ماده|بند|اصل|سوال|سؤال|پرسش|پیوست|جدول)\s*(?:شماره\s*)?\d+(?:[-/.]\d+)*"
    r")"
)
_NUMBERED_TITLE_PATTERN: Final[re.Pattern[str]] = re.compile(
    _DECORATION + r"(?P<number>\d+)\s*[.)\-]\s*(?P<title>[^:：\n]{1,60})[:：]"
)
_HEADING_STRIP: Final[str] = " \t▪•●◦■□◆►-–—*·:："
_DECORATION_ONLY_LINE: Final[re.Pattern[str]] = re.compile(r"^[\W_]*$")
_SPACES: Final[re.Pattern[str]] = re.compile(r"\s+")


def standardize_document_blocks(blocks: Sequence[Block]) -> list[NormalizedBlock]:
    """Drop decoration-only content and attach an inherited section label to every block."""
    cleaned = [block for block in map(_strip_decoration_lines, blocks) if block.text]
    return _drop_orphan_headings(_assign_sections(cleaned))


def detect_section_label(text: str) -> str | None:
    """Return the structural label that opens ``text``, if any.

    A chapter heading immediately followed by an article line yields the more
    specific article label.
    """
    first_line, _, rest = text.partition("\n")
    if match := _CHAPTER_PATTERN.match(first_line):
        nested = _MARKER_PATTERN.match(rest.split("\n", 1)[0]) if rest else None
        return _SPACES.sub(" ", (nested or match)["label"]).strip()
    if match := _MARKER_PATTERN.match(first_line):
        return _SPACES.sub(" ", match["label"]).strip()
    if match := _NUMBERED_TITLE_PATTERN.match(first_line):
        return f"{match['number']}. {match['title'].strip()}"
    if is_heading_only(first_line):
        return first_line.strip(_HEADING_STRIP)
    return None


def is_heading_only(text: str) -> bool:
    """A single short line terminated by a colon is a pure heading."""
    stripped = text.strip()
    return "\n" not in stripped and len(stripped) <= HEADING_MAX_CHARS and stripped.endswith((":", "："))


def _strip_decoration_lines(block: Block) -> Block:
    lines = [line for line in block.text.split("\n") if not _DECORATION_ONLY_LINE.match(line)]
    return block.model_copy(update={"text": "\n".join(lines).strip()})


def _assign_sections(blocks: Sequence[Block]) -> list[NormalizedBlock]:
    current = DEFAULT_SECTION
    labelled: list[NormalizedBlock] = []
    for block in blocks:
        if block.kind == "table_row":
            section = block.key or current
        elif block.kind == "footnote":
            section = f"{FOOTNOTE_LABEL} {block.key}".strip()
        else:
            current = detect_section_label(block.text) or current
            section = current
        labelled.append(NormalizedBlock(kind=block.kind, text=block.text, section=section))
    return labelled


def _drop_orphan_headings(blocks: Sequence[NormalizedBlock]) -> list[NormalizedBlock]:
    """Remove colon headings that introduce no paragraph content in their own section."""
    kept: list[NormalizedBlock] = []
    for index, block in enumerate(blocks):
        following = blocks[index + 1] if index + 1 < len(blocks) else None
        introduces_content = (
            following is not None and following.kind == "paragraph" and following.section == block.section
        )
        if block.kind == "paragraph" and is_heading_only(block.text) and not introduces_content:
            continue
        kept.append(block)
    return kept
