"""Generic ``DocumentMetadata`` inference from header text and filename.

All rules are corpus-agnostic: header regexes for document numbers, dates and
issuers, falling back to the filename stem and 4-digit year tokens. Patterns are
tolerant of Arabic/Persian script variants because ingestion never normalizes
characters (that is preprocessing's job).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Final

from rag.schemas import AuthorityLevel, Block, DocumentMetadata

HEADER_LINE_LIMIT: Final[int] = 5
UNKNOWN: Final[str] = "unknown"
TABULAR_EXTENSIONS: Final[frozenset[str]] = frozenset({".csv"})

_DIGIT: Final[str] = "[0-9۰-۹٠-٩]"
_YE: Final[str] = "[یيى]"
_KAF: Final[str] = "[کك]"
_DATE: Final[str] = rf"{_DIGIT}{{4}}\s*/\s*{_DIGIT}{{1,2}}\s*/\s*{_DIGIT}{{1,2}}"

_DATED_PATTERN: Final[re.Pattern[str]] = re.compile(
    rf"(?:تار{_YE}خ|مورخ)[^\n0-9۰-۹٠-٩]{{0,25}}(?P<date>{_DATE})"
)
_ANY_DATE_PATTERN: Final[re.Pattern[str]] = re.compile(rf"(?P<date>{_DATE})")
_YEAR_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?<![0-9۰-۹٠-٩])(?P<year>[0-9۰-۹٠-٩]{4})(?![0-9۰-۹٠-٩])"
)
_DOC_NUMBER_PATTERN: Final[re.Pattern[str]] = re.compile(
    rf"شماره[^:：\n0-9۰-۹٠-٩]{{0,30}}[:：]?\s*"
    rf"(?P<id>(?:[^\W\d_]{{1,4}}-)?{_DIGIT}+(?:\s*/\s*{_DIGIT}+)+)"
)
_LABELED_ISSUER_PATTERN: Final[re.Pattern[str]] = re.compile(
    rf"(?:صادر\s*{_KAF}ننده|ته{_YE}ه[\u200c\s]*{_KAF}ننده|مرجع\s+صدور)\s*[:：]\s*(?P<issuer>[^|\n]+)"
)
_ORGANIZATION_PATTERN: Final[re.Pattern[str]] = re.compile(
    rf"بان{_KAF}|اداره|مد{_YE}ر{_YE}ت|واحد|{_KAF}ارگروه|سازمان|مر{_KAF}ز|شورا|ه{_YE}أت"
)
_SEGMENT_SPLIT: Final[re.Pattern[str]] = re.compile(r"\s+[—–\-|]\s+")

_INFORMAL_PATTERN: Final[re.Pattern[str]] = re.compile(
    rf"پرسش|سؤال|سوال|{_YE}ادداشت|FAQ|راهنما{_YE}\s*سر{_YE}ع", re.IGNORECASE
)
_INTERNAL_PATTERN: Final[re.Pattern[str]] = re.compile(
    rf"(?:بخشنامه|دستورالعمل|ابلاغ{_YE}ه|مصوبه)\s+داخل{_YE}|محرمانه"
)
_TABULAR_PATTERN: Final[re.Pattern[str]] = re.compile(r"جدول|تعرفه")
_AMENDMENT_PATTERN: Final[re.Pattern[str]] = re.compile(
    rf"اصلاح{_YE}ه|متمم|الحاق{_YE}ه"
)


def extract_header_lines(blocks: Sequence[Block], limit: int = HEADER_LINE_LIMIT) -> list[str]:
    """Return the first ``limit`` non-empty lines of prose (paragraph) blocks."""
    lines: list[str] = []
    for block in blocks:
        if block.kind != "paragraph":
            continue
        lines.extend(line.strip() for line in block.text.splitlines() if line.strip())
        if len(lines) >= limit:
            break
    return lines[:limit]


def infer_metadata(
    *, source_file: str, stem: str, extension: str, header_lines: Sequence[str]
) -> DocumentMetadata:
    header = "\n".join(header_lines)
    title = "\n".join([stem.replace("_", " "), *header_lines[:1]])
    doc_number = infer_doc_number(header)
    return DocumentMetadata(
        doc_id=doc_number or stem,
        source_file=source_file,
        effective_date=infer_effective_date(header, stem),
        issuer=infer_issuer(header_lines),
        authority_level=infer_authority_level(
            title=title, header=f"{title}\n{header}", extension=extension,
            has_doc_number=doc_number is not None,
        ),
    )


def infer_doc_number(header: str) -> str | None:
    match = _DOC_NUMBER_PATTERN.search(header)
    return re.sub(r"\s+", "", match["id"]) if match else None


def infer_effective_date(header: str, stem: str) -> str:
    for pattern in (_DATED_PATTERN, _ANY_DATE_PATTERN):
        if match := pattern.search(header):
            return re.sub(r"\s+", "", match["date"])
    for text in (stem, header):
        if match := _YEAR_PATTERN.search(text):
            return match["year"]
    return UNKNOWN


def infer_issuer(header_lines: Sequence[str]) -> str:
    for line in header_lines:
        if match := _LABELED_ISSUER_PATTERN.search(line):
            return match["issuer"].strip()
    for line in header_lines:
        for segment in _SEGMENT_SPLIT.split(line):
            if _ORGANIZATION_PATTERN.search(segment):
                return segment.strip()
    return UNKNOWN


def infer_authority_level(
    *, title: str, header: str, extension: str, has_doc_number: bool
) -> AuthorityLevel:
    """Classify the authority tier with generic, ordered keyword rules."""
    if _INFORMAL_PATTERN.search(title):
        return "informal_note"
    if _INTERNAL_PATTERN.search(header):
        return "internal_directive"
    if extension in TABULAR_EXTENSIONS or _TABULAR_PATTERN.search(title):
        return "tabular_schedule"
    if _AMENDMENT_PATTERN.search(title):
        return "official_amendment"
    return "official_circular" if has_doc_number else "informal_note"
