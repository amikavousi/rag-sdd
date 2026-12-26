"""Resolves the active provider adapters from ``models/config.py``."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Final

from models.config import ModelSettings, get_model_settings
from models.interfaces import BaseEmbeddingProvider, BaseLLMProvider
from models.local_stub import LocalOnPremEmbeddingProvider, LocalOnPremLLMProvider


def _gemini_llm(settings: ModelSettings) -> BaseLLMProvider:
    from models.gemini import GeminiLLMProvider  # lazy: cloud SDK is never loaded on-prem

    return GeminiLLMProvider(settings)


def _gemini_embedding(settings: ModelSettings) -> BaseEmbeddingProvider:
    from models.gemini import GeminiEmbeddingProvider  # lazy: cloud SDK is never loaded on-prem

    return GeminiEmbeddingProvider(settings)


_LLM_BUILDERS: Final[Mapping[str, Callable[[ModelSettings], BaseLLMProvider]]] = MappingProxyType(
    {"gemini": _gemini_llm, "local_onprem": LocalOnPremLLMProvider}
)
_EMBEDDING_BUILDERS: Final[Mapping[str, Callable[[ModelSettings], BaseEmbeddingProvider]]] = (
    MappingProxyType({"gemini": _gemini_embedding, "local_onprem": LocalOnPremEmbeddingProvider})
)


def create_llm_provider(settings: ModelSettings | None = None) -> BaseLLMProvider:
    resolved = settings or get_model_settings()
    resolved.assert_egress_allowed()
    return _LLM_BUILDERS[resolved.model_provider](resolved)


def create_embedding_provider(settings: ModelSettings | None = None) -> BaseEmbeddingProvider:
    resolved = settings or get_model_settings()
    resolved.assert_egress_allowed()
    return _EMBEDDING_BUILDERS[resolved.model_provider](resolved)
