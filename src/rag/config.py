"""Scoped configuration for the core RAG engine.

Owned keys: CORPUS_DIR, RAG_CHUNK_MAX_CHARS, RAG_CHUNK_OVERLAP, RAG_TOP_K,
RAG_MIN_SCORE_THRESHOLD.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Self

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from models.config import ENV_FILE, PROJECT_ROOT

__all__ = ["ENV_FILE", "PROJECT_ROOT", "RagSettings", "get_rag_settings", "resolve_project_path"]


def resolve_project_path(path: Path) -> Path:
    """Resolve ``path`` against the rag/ project root (never the caller's CWD)."""
    expanded = path.expanduser()
    return expanded if expanded.is_absolute() else (PROJECT_ROOT / expanded).resolve()


class RagSettings(BaseSettings):
    """Validated RAG settings hydrated from the root ``.env``."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore", validate_default=True
    )

    corpus_dir: Path = Path("../materials")
    rag_chunk_max_chars: int = Field(default=700, ge=1)
    rag_chunk_overlap: int = Field(default=80, ge=0)
    rag_top_k: int = Field(default=5, ge=1)
    rag_min_score_threshold: float = Field(default=0.20, ge=0.0, le=1.0)

    @field_validator("corpus_dir")
    @classmethod
    def _resolve_corpus_dir(cls, value: Path) -> Path:
        return resolve_project_path(value)

    @model_validator(mode="after")
    def _validate_overlap(self) -> Self:
        if self.rag_chunk_overlap >= self.rag_chunk_max_chars:
            raise ValueError("RAG_CHUNK_OVERLAP must be strictly smaller than RAG_CHUNK_MAX_CHARS.")
        return self


@lru_cache(maxsize=1)
def get_rag_settings() -> RagSettings:
    return RagSettings()
