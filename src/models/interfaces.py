"""Provider-agnostic contracts for LLM and embedding adapters.

No vendor SDK type may cross this boundary: adapters accept and return plain
Python types only.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel


class ModelProviderError(Exception):
    """Base class for every failure raised by the model gateway."""


class PrivacyViolationError(ModelProviderError):
    """Raised when a cloud adapter is requested while ``APP_ENV=on_premise``."""


class ProviderError(ModelProviderError):
    """Raised when an upstream model provider fails or returns unusable output."""


class BaseLLMProvider(ABC):
    """Generates schema-constrained JSON from a system instruction and a prompt."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the underlying generation model."""

    @abstractmethod
    def generate_json(self, system: str, prompt: str, schema: type[BaseModel]) -> dict[str, Any]:
        """Return a JSON object constrained by ``schema``.

        Raises:
            ProviderError: upstream failure or non-JSON output.
            NotImplementedError: when invoked on a TODO stub adapter.
        """


class BaseEmbeddingProvider(ABC):
    """Maps texts to dense vectors."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per input text, preserving input order.

        Raises:
            ProviderError: upstream failure or inconsistent output.
            NotImplementedError: when invoked on a TODO stub adapter.
        """
