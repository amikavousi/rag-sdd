"""Active PoC adapter: Gemini LLM + Gemini Embedding via ``google-genai``.

v1.0 intentionally uses the Gemini API because the developer laptop has no GPU.
Bank production permits self-hosted models only (see ``local_stub.py``).
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from typing import Any, Final

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel

from models.config import ModelSettings
from models.interfaces import BaseEmbeddingProvider, BaseLLMProvider, ProviderError

logger = logging.getLogger(__name__)

_EMBED_BATCH_SIZE: Final[int] = 25
_MAX_ATTEMPTS: Final[int] = 4
_BACKOFF_SECONDS: Final[float] = 2.0
_RETRY_BUFFER_SECONDS: Final[float] = 1.0
_MAX_RETRY_DELAY_SECONDS: Final[float] = 65.0
_RETRYABLE_STATUS: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})
_RETRY_IN_MESSAGE: Final[re.Pattern[str]] = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)
_DURATION_SECONDS: Final[re.Pattern[str]] = re.compile(r"^(\d+(?:\.\d+)?)s$")
# JSON-Schema keywords understood by the Gemini response-schema dialect.
_SCHEMA_KEYS: Final[frozenset[str]] = frozenset(
    {"type", "properties", "required", "items", "enum", "description", "format",
     "nullable", "minItems", "maxItems", "minimum", "maximum", "anyOf"}
)


def _create_client(settings: ModelSettings) -> genai.Client:
    settings.assert_egress_allowed()
    return genai.Client(api_key=settings.gemini_api_key.get_secret_value())


def _extract_retry_delay(exc: genai_errors.APIError) -> float | None:
    """Read server-requested retry delay (seconds) from Gemini RetryInfo or message."""
    delays: list[float] = []
    if isinstance(exc.details, dict):
        items = exc.details.get("error", {}).get("details")
        if isinstance(items, list):
            for entry in items:
                if isinstance(entry, dict) and isinstance(entry.get("retryDelay"), str):
                    if match := _DURATION_SECONDS.match(entry["retryDelay"].strip()):
                        delays.append(float(match.group(1)))
    if match := _RETRY_IN_MESSAGE.search(exc.message or str(exc)):
        delays.append(float(match.group(1)))
    return max(delays) if delays else None


def _call_with_retry[T](operation: Callable[[], T]) -> T:
    """Run ``operation`` with backoff, honoring Gemini 429 ``retryDelay`` hints."""
    attempt = 1
    while True:
        try:
            return operation()
        except genai_errors.APIError as exc:
            hint = _extract_retry_delay(exc)
            if (
                exc.code not in _RETRYABLE_STATUS
                or attempt >= _MAX_ATTEMPTS
                or (hint is not None and hint > _MAX_RETRY_DELAY_SECONDS)
            ):
                raise ProviderError(f"Gemini API error ({exc.code}): {exc}") from exc
            backoff = _BACKOFF_SECONDS * 2 ** (attempt - 1)
            delay = max(backoff, hint + _RETRY_BUFFER_SECONDS) if hint is not None else backoff
            logger.warning(
                "Gemini transient error %s (attempt %d/%d); retrying in %.1fs",
                exc.code,
                attempt,
                _MAX_ATTEMPTS,
                delay,
            )
            time.sleep(delay)
            attempt += 1
        except Exception as exc:  # noqa: BLE001 - never leak vendor/transport exception types
            raise ProviderError(f"Gemini request failed: {exc}") from exc


def to_gemini_schema(schema: type[BaseModel]) -> dict[str, Any]:
    """Convert a Pydantic model into the Gemini response-schema dialect.

    Inlines ``$ref`` definitions and drops keywords Gemini rejects (e.g.
    ``additionalProperties``, ``title``). Closed-schema enforcement is
    re-applied downstream by Pydantic ``extra="forbid"`` validation.
    """
    json_schema = schema.model_json_schema()
    return _sanitize_schema_node(json_schema, json_schema.get("$defs", {}))


def _sanitize_schema_node(node: Any, definitions: dict[str, Any]) -> Any:
    if isinstance(node, list):
        return [_sanitize_schema_node(item, definitions) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        return _sanitize_schema_node(definitions[node["$ref"].rsplit("/", 1)[-1]], definitions)
    sanitized: dict[str, Any] = {}
    for key, value in node.items():
        if key not in _SCHEMA_KEYS:
            continue
        if key == "properties":
            sanitized[key] = {name: _sanitize_schema_node(sub, definitions) for name, sub in value.items()}
        elif key == "type" and isinstance(value, str):
            sanitized[key] = value.upper()
        else:
            sanitized[key] = _sanitize_schema_node(value, definitions)
    return sanitized


def _parse_json_object(text: str | None) -> dict[str, Any]:
    if not text:
        raise ProviderError("Gemini returned an empty response.")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProviderError(f"Gemini returned non-JSON output: {exc}") from exc
    if not isinstance(payload, dict):
        raise ProviderError("Gemini returned JSON that is not an object.")
    return payload


class GeminiLLMProvider(BaseLLMProvider):
    """Gemini generation with native JSON-schema enforcement."""

    def __init__(self, settings: ModelSettings) -> None:
        self._client = _create_client(settings)
        self._model_name = settings.llm_model_name
        self._temperature = settings.llm_temperature

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate_json(self, system: str, prompt: str, schema: type[BaseModel]) -> dict[str, Any]:
        config = genai_types.GenerateContentConfig(
            system_instruction=system,
            temperature=self._temperature,
            response_mime_type="application/json",
            response_schema=to_gemini_schema(schema),
        )
        response = _call_with_retry(
            lambda: self._client.models.generate_content(
                model=self._model_name, contents=prompt, config=config
            )
        )
        return _parse_json_object(response.text)


class GeminiEmbeddingProvider(BaseEmbeddingProvider):
    """Gemini dense embeddings, batched to respect request-size limits."""

    def __init__(self, settings: ModelSettings) -> None:
        self._client = _create_client(settings)
        self._model_name = settings.embedding_model_name

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), _EMBED_BATCH_SIZE):
            vectors.extend(self._embed_batch(texts[start : start + _EMBED_BATCH_SIZE]))
        return vectors

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        response = _call_with_retry(
            lambda: self._client.models.embed_content(model=self._model_name, contents=batch)
        )
        embeddings = response.embeddings or []
        if len(embeddings) != len(batch):
            raise ProviderError(
                f"Gemini returned {len(embeddings)} embeddings for {len(batch)} inputs."
            )
        return [list(embedding.values or []) for embedding in embeddings]
