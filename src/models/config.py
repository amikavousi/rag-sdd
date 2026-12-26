"""Scoped configuration for the model gateway, including the APP_ENV privacy guard.

Owned keys: APP_ENV, MODEL_PROVIDER, GEMINI_API_KEY, LLM_MODEL_NAME,
LLM_TEMPERATURE, EMBEDDING_MODEL_NAME.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Final, Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from models.interfaces import PrivacyViolationError

# src/models/config.py -> parents[2] == rag/ project root.
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
ENV_FILE: Final[Path] = PROJECT_ROOT / ".env"

AppEnv = Literal["poc_cloud", "on_premise"]
ModelProviderName = Literal["gemini", "local_onprem"]

CLOUD_PROVIDERS: Final[frozenset[str]] = frozenset({"gemini"})


class ModelSettings(BaseSettings):
    """Validated model-gateway settings hydrated from the root ``.env``."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=(),
    )

    app_env: AppEnv = "poc_cloud"
    model_provider: ModelProviderName = "gemini"
    gemini_api_key: SecretStr = SecretStr("")
    llm_model_name: str = Field(default="gemini-3.5-flash-lite", min_length=1)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    embedding_model_name: str = Field(default="gemini-embedding-001", min_length=1)

    @property
    def uses_cloud_provider(self) -> bool:
        return self.model_provider in CLOUD_PROVIDERS

    def assert_egress_allowed(self) -> None:
        """Block any cloud adapter when running in the on-premise environment."""
        if self.app_env == "on_premise" and self.uses_cloud_provider:
            raise PrivacyViolationError(
                f"MODEL_PROVIDER={self.model_provider!r} is a cloud adapter and is blocked "
                "when APP_ENV='on_premise'; use a self-hosted provider instead."
            )

    @model_validator(mode="after")
    def _validate_provider(self) -> Self:
        self.assert_egress_allowed()
        if self.model_provider == "gemini" and not self.gemini_api_key.get_secret_value().strip():
            raise ValueError("GEMINI_API_KEY must be non-empty when MODEL_PROVIDER='gemini'.")
        return self


@lru_cache(maxsize=1)
def get_model_settings() -> ModelSettings:
    return ModelSettings()
