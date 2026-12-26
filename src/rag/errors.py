"""Domain exceptions raised by the RAG engine.

Model-gateway errors are re-exported so the transport layer depends on ``rag``
only (``api -> rag -> models``).
"""

from __future__ import annotations

from models.interfaces import ModelProviderError, PrivacyViolationError, ProviderError

__all__ = [
    "ContractValidationError",
    "CorpusNotFoundError",
    "DimensionMismatchError",
    "DocumentParseError",
    "IndexNotReadyError",
    "ModelProviderError",
    "PrivacyViolationError",
    "ProviderError",
    "RagError",
    "UnsupportedFormatError",
]


class RagError(Exception):
    """Base class for RAG engine failures."""


class CorpusNotFoundError(RagError):
    """Corpus directory is missing or contains zero supported files."""


class UnsupportedFormatError(RagError):
    """A single file was requested whose extension has no registered parser."""


class DocumentParseError(RagError):
    """A source file could not be read or parsed."""


class IndexNotReadyError(RagError):
    """A search was requested before any index was built or loaded."""


class DimensionMismatchError(RagError):
    """Vector dimensions or counts are inconsistent with the persisted index."""


class ContractValidationError(RagError):
    """LLM output violated the closed JSON schema or the citation whitelist."""
