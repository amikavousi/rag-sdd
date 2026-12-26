"""Okapi BM25 lexical ranking with lightweight Persian morphological analysis."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Final

# Letters/digits runs; ZWNJ and punctuation act as separators.
_TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(r"[^\W_]+")

# Universal Persian function words carrying no domain signal.
_PERSIAN_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "و", "در", "به", "از", "که", "این", "آن", "با", "را", "است", "می", "برای",
        "یا", "تا", "بر", "شود", "شده", "باشد", "دارد", "کرد", "کند", "نیز", "هم",
        "هر", "یک", "چه", "آیا", "های", "ها", "ای", "تر", "ترین", "بوده", "هستند",
        "نیست", "اما", "ولی", "اگر", "چقدر",
    }
)


def tokenize(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(text.lower())


def stem_persian(token: str) -> str:
    """Light inflectional suffix stripping (plurals and ezafe/indefinite 'ی')."""
    if len(token) >= 5 and token.endswith("های"):
        token = token[:-3]
    elif len(token) >= 5 and token.endswith("ها"):
        token = token[:-2]
    elif len(token) >= 6 and token.endswith("ان"):
        token = token[:-2]
    if len(token) >= 4 and token.endswith(("ای", "وی")):
        token = token[:-1]
    elif len(token) >= 5 and token.endswith("ی"):
        token = token[:-1]
    return token


def analyze_tokens(text: str) -> list[str]:
    """Tokenize, drop Persian function stopwords and apply light stemming."""
    return [stem_persian(token) for token in tokenize(text) if token not in _PERSIAN_STOPWORDS]


class BM25Index:
    """Classic Okapi BM25 (``k1``/``b`` parameterized) with an inverted index."""

    def __init__(self, documents: Sequence[tuple[str, str]], k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b
        self._doc_ids = [doc_id for doc_id, _ in documents]
        self._term_freqs = [Counter(analyze_tokens(text)) for _, text in documents]
        self._lengths = [sum(freqs.values()) for freqs in self._term_freqs]
        self._avg_length = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0
        self._postings: dict[str, list[int]] = defaultdict(list)
        for index, freqs in enumerate(self._term_freqs):
            for term in freqs:
                self._postings[term].append(index)
        total = len(documents)
        self._idf = {
            term: math.log(1.0 + (total - len(postings) + 0.5) / (len(postings) + 0.5))
            for term, postings in self._postings.items()
        }

    @property
    def size(self) -> int:
        return len(self._doc_ids)

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        """Return ``[(doc_id, score), ...]`` best-first, excluding zero-score documents."""
        scores: dict[int, float] = defaultdict(float)
        for term in set(analyze_tokens(query)):
            idf = self._idf.get(term)
            if idf is None:
                continue
            for index in self._postings[term]:
                scores[index] += idf * self._term_weight(index, term)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], self._doc_ids[item[0]]))
        return [(self._doc_ids[index], score) for index, score in ranked[:top_k] if score > 0.0]

    def _term_weight(self, index: int, term: str) -> float:
        frequency = self._term_freqs[index][term]
        length_ratio = self._lengths[index] / self._avg_length if self._avg_length else 0.0
        denominator = frequency + self._k1 * (1.0 - self._b + self._b * length_ratio)
        return frequency * (self._k1 + 1.0) / denominator
