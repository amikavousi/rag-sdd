"""Scoped configuration for the vectorize sub-module.

Owned keys: VECTORIZE_PERSIST_DIR, VECTORIZE_METRIC.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from rag.config import ENV_FILE, resolve_project_path


class VectorizeSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore", validate_default=True
    )

    vectorize_persist_dir: Path = Path("./data/index")
    vectorize_metric: Literal["cosine"] = "cosine"

    @field_validator("vectorize_persist_dir")
    @classmethod
    def _resolve_persist_dir(cls, value: Path) -> Path:
        return resolve_project_path(value)


@lru_cache(maxsize=1)
def get_vectorize_settings() -> VectorizeSettings:
    return VectorizeSettings()
