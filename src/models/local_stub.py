"""Interface-compliant on-premise adapters (architectural TODO stubs).

Bank production permits self-hosted models only. These stubs pin the contract so
switching ``MODEL_PROVIDER=gemini -> local_onprem`` requires zero edits in
``src/rag``.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from models.config import ModelSettings
from models.interfaces import BaseEmbeddingProvider, BaseLLMProvider


class LocalOnPremLLMProvider(BaseLLMProvider):
    """TODO(on-prem): call a self-hosted vLLM/Ollama OpenAI-compatible endpoint.

    Implementation contract:
      * endpoint URL must resolve inside the bank network (egress blocked);
      * use guided/structured decoding with ``schema.model_json_schema()``;
      * map transport failures to ``ProviderError``.
    """

    def __init__(self, settings: ModelSettings) -> None:
        self._model_name = settings.llm_model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate_json(self, system: str, prompt: str, schema: type[BaseModel]) -> dict[str, Any]:
        raise NotImplementedError(
            "TODO(on-prem): self-hosted vLLM/Ollama generation adapter is not implemented in v1.0."
        )


class LocalOnPremEmbeddingProvider(BaseEmbeddingProvider):
    """TODO(on-prem): serve BAAI/bge-m3 locally (GPU) and return dense vectors.

    Implementation contract: batch inputs, preserve order, map failures to
    ``ProviderError``; an optional GPU cross-encoder reranker belongs here too.
    """

    def __init__(self, settings: ModelSettings) -> None:
        self._model_name = settings.embedding_model_name

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError(
            "TODO(on-prem): local BGE-M3 embedding adapter is not implemented in v1.0."
        )
