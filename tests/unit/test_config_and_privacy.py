from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from api.config import ApiSettings
from models.config import PROJECT_ROOT, ModelSettings
from models.factory import create_embedding_provider, create_llm_provider
from models.interfaces import PrivacyViolationError
from models.local_stub import LocalOnPremEmbeddingProvider, LocalOnPremLLMProvider
from rag.config import RagSettings
from rag.pipeline.contracts import GroundedAnswer
from rag.vectorize.config import VectorizeSettings


# --------------------------------------------------------------------------- privacy guard
def test_on_premise_blocks_cloud_provider_at_config_time() -> None:
    with pytest.raises(PrivacyViolationError):
        ModelSettings(_env_file=None, app_env="on_premise", model_provider="gemini", gemini_api_key="key")


def test_factory_re_checks_privacy_guard() -> None:
    unsafe = ModelSettings.model_construct(app_env="on_premise", model_provider="gemini")
    with pytest.raises(PrivacyViolationError):
        create_llm_provider(unsafe)
    with pytest.raises(PrivacyViolationError):
        create_embedding_provider(unsafe)


def test_gemini_requires_non_empty_key() -> None:
    with pytest.raises(ValidationError):
        ModelSettings(_env_file=None, model_provider="gemini", gemini_api_key="  ")


@pytest.mark.parametrize("temperature", [-0.1, 1.1])
def test_temperature_is_bounded(temperature: float) -> None:
    with pytest.raises(ValidationError):
        ModelSettings(_env_file=None, model_provider="local_onprem", llm_temperature=temperature)


def test_local_onprem_stub_is_selected_and_raises_not_implemented() -> None:
    settings = ModelSettings(_env_file=None, app_env="on_premise", model_provider="local_onprem")
    llm = create_llm_provider(settings)
    embedder = create_embedding_provider(settings)
    assert isinstance(llm, LocalOnPremLLMProvider)
    assert isinstance(embedder, LocalOnPremEmbeddingProvider)
    with pytest.raises(NotImplementedError):
        llm.generate_json("system", "prompt", GroundedAnswer)
    with pytest.raises(NotImplementedError):
        embedder.embed(["text"])


# --------------------------------------------------------------------------- scoped configs
def test_rag_paths_resolve_relative_to_project_root() -> None:
    settings = RagSettings(_env_file=None, corpus_dir=Path("../materials"))
    assert settings.corpus_dir == (PROJECT_ROOT / "../materials").resolve()
    absolute = RagSettings(_env_file=None, corpus_dir=Path("/srv/corpus"))
    assert absolute.corpus_dir == Path("/srv/corpus")


@pytest.mark.parametrize(
    "overrides",
    [
        {"rag_chunk_max_chars": 100, "rag_chunk_overlap": 100},
        {"rag_top_k": 0},
        {"rag_min_score_threshold": 1.5},
        {"rag_min_score_threshold": -0.1},
    ],
)
def test_rag_settings_validation(overrides: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        RagSettings(_env_file=None, **overrides)


def test_vectorize_settings() -> None:
    settings = VectorizeSettings(_env_file=None, vectorize_persist_dir=Path("./data/index"))
    assert settings.vectorize_persist_dir == (PROJECT_ROOT / "data" / "index").resolve()
    with pytest.raises(ValidationError):
        VectorizeSettings(_env_file=None, vectorize_metric="dot")


@pytest.mark.parametrize("port", [0, 65536])
def test_api_port_range(port: int) -> None:
    with pytest.raises(ValidationError):
        ApiSettings(_env_file=None, api_port=port)


def test_api_max_top_k_lower_bound() -> None:
    with pytest.raises(ValidationError):
        ApiSettings(_env_file=None, api_max_top_k=0)
