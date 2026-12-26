"""Persian script, numeral and invisible-character canonicalization.

The identical canonicalization is applied to documents and to incoming queries.
Numeric values are never altered: only digit *scripts* and separator glyphs are
unified (e.g. ``"۱۰٬۰۰۰"`` -> ``"10,000"``).
"""

from __future__ import annotations

import re
from typing import Final

_ZWNJ: Final[str] = "\u200c"

_CHARACTER_MAP: Final[dict[str, str]] = {
    # Arabic -> Persian letter variants
    "ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "ۀ": "ه", "ہ": "ه",
    "أ": "ا", "إ": "ا", "ٱ": "ا",
    # Arabic numeric separators
    "٬": ",", "٫": ".",
    # Exotic spaces -> regular space
    "\u00a0": " ", "\u2002": " ", "\u2003": " ", "\u2004": " ", "\u2005": " ",
    "\u2006": " ", "\u2007": " ", "\u2008": " ", "\u2009": " ", "\u200a": " ", "\u202f": " ",
    # Invisible / bidi controls, BOM, soft hyphen and tatweel are dropped
    "\ufeff": "", "\u200b": "", "\u200d": "", "\u200e": "", "\u200f": "",
    "\u202a": "", "\u202b": "", "\u202c": "", "\u202d": "", "\u202e": "",
    "\u2066": "", "\u2067": "", "\u2068": "", "\u2069": "", "\u00ad": "", "\u0640": "",
}
_CHARACTER_MAP.update({persian: str(value) for value, persian in enumerate("۰۱۲۳۴۵۶۷۸۹")})
_CHARACTER_MAP.update({arabic: str(value) for value, arabic in enumerate("٠١٢٣٤٥٦٧٨٩")})
_TRANSLATION: Final[dict[int, str]] = str.maketrans(_CHARACTER_MAP)

_DIACRITICS: Final[re.Pattern[str]] = re.compile("[\u064b-\u065f\u0670\u06d6-\u06ed]")
_ZWNJ_RUN: Final[re.Pattern[str]] = re.compile(f"{_ZWNJ}{{2,}}")
_ZWNJ_NEXT_TO_SPACE: Final[re.Pattern[str]] = re.compile(f"[ \\t]*{_ZWNJ}[ \\t]+|[ \\t]+{_ZWNJ}")
_INLINE_WHITESPACE: Final[re.Pattern[str]] = re.compile(r"[ \t\f\v]+")
_EXCESS_NEWLINES: Final[re.Pattern[str]] = re.compile(r"\n{3,}")


def normalize_persian_text(text: str) -> str:
    """Canonicalize script variants, digits, BOM/ZWNJ and whitespace."""
    return _canonicalize_whitespace(_canonicalize_zwnj(_canonicalize_characters(text)))


def canonicalize_query(query: str) -> str:
    """Apply exactly the document canonicalization to a user query."""
    return normalize_persian_text(query)


def _canonicalize_characters(text: str) -> str:
    return _DIACRITICS.sub("", text.translate(_TRANSLATION))


def _canonicalize_zwnj(text: str) -> str:
    return _ZWNJ_NEXT_TO_SPACE.sub(" ", _ZWNJ_RUN.sub(_ZWNJ, text))


def _canonicalize_whitespace(text: str) -> str:
    unified = _INLINE_WHITESPACE.sub(" ", text.replace("\r\n", "\n").replace("\r", "\n"))
    lines = (line.strip().strip(_ZWNJ).strip() for line in unified.split("\n"))
    return _EXCESS_NEWLINES.sub("\n\n", "\n".join(lines)).strip()
