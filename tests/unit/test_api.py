from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from api.config import get_api_settings
from rag.errors import (
    ContractValidationError,
    CorpusNotFoundError,
    DocumentParseError,
    IndexNotReadyError,
    PrivacyViolationError,
    ProviderError,
)
from rag.schemas import IngestReport, QueryMeta, QueryResponse


class FakeEngine:
    def __init__(self) -> None:
        self.app_env = "poc_cloud"
        self.indexed_chunks = 3
        self.query_error: Exception | None = None
        self.ingest_error: Exception | None = None
        self.last_rebuild: bool | None = None

    def load_existing_index(self) -> bool:
        return True

    def query(self, query: str, top_k: int | None = None) -> QueryResponse:
        if self.query_error:
            raise self.query_error
        return QueryResponse(
            query=query, status="unanswerable", answer="-", citations=[], policy_notes=[],
            meta=QueryMeta(top_score=0.0, model="fake"),
        )

    def ingest(self, rebuild: bool = False) -> IngestReport:
        if self.ingest_error:
            raise self.ingest_error
        self.last_rebuild = rebuild
        return IngestReport(documents_loaded=1, chunks_indexed=3)


@pytest.fixture
def engine() -> FakeEngine:
    return FakeEngine()


@pytest.fixture
def client(engine: FakeEngine) -> Iterator[TestClient]:
    with TestClient(create_app(engine_factory=lambda: engine)) as test_client:  # type: ignore[arg-type,return-value]
        yield test_client


def test_health(client: TestClient) -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "app_env": "poc_cloud", "indexed_chunks": 3}


def test_query_success(client: TestClient) -> None:
    response = client.post("/api/v1/query", json={"query": "پرسش", "top_k": 3})
    assert response.status_code == 200
    assert response.json()["status"] == "unanswerable"


def test_query_validation(client: TestClient) -> None:
    max_top_k = get_api_settings().api_max_top_k
    assert client.post("/api/v1/query", json={"query": "   "}).status_code == 400
    assert client.post("/api/v1/query", json={"query": "q", "top_k": max_top_k + 1}).status_code == 422
    assert client.post("/api/v1/query", json={"query": "q", "top_k": 0}).status_code == 422
    assert client.post("/api/v1/query", json={"top_k": 3}).status_code == 422
    assert client.post("/api/v1/query", json={"query": "q", "corpus_dir": "/etc"}).status_code == 422


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ContractValidationError("bad"), 502),
        (IndexNotReadyError("empty"), 503),
        (ProviderError("down"), 503),
        (PrivacyViolationError("blocked"), 503),
    ],
)
def test_query_error_mapping(client: TestClient, engine: FakeEngine, error: Exception, expected: int) -> None:
    engine.query_error = error
    assert client.post("/api/v1/query", json={"query": "q"}).status_code == expected


def test_ingest_success_and_path_injection_rejected(client: TestClient, engine: FakeEngine) -> None:
    response = client.post("/api/v1/ingest", json={"rebuild": True})
    assert response.status_code == 200
    assert response.json() == {"documents_loaded": 1, "chunks_indexed": 3, "status": "ready"}
    assert engine.last_rebuild is True
    assert client.post("/api/v1/ingest").status_code == 200
    assert engine.last_rebuild is False
    assert client.post("/api/v1/ingest", json={"corpus_dir": "../../etc"}).status_code == 422


@pytest.mark.parametrize(
    ("error", "expected"),
    [(CorpusNotFoundError("missing"), 404), (DocumentParseError("broken"), 500), (ProviderError("down"), 500)],
)
def test_ingest_error_mapping(client: TestClient, engine: FakeEngine, error: Exception, expected: int) -> None:
    engine.ingest_error = error
    assert client.post("/api/v1/ingest", json={}).status_code == expected


def test_degraded_mode_when_engine_cannot_start() -> None:
    def failing_factory() -> FakeEngine:
        raise PrivacyViolationError("cloud adapter blocked")

    with TestClient(create_app(engine_factory=failing_factory)) as test_client:  # type: ignore[arg-type]
        response = test_client.get("/api/v1/health")
    assert response.status_code == 503
    assert "PrivacyViolationError" in response.json()["detail"]
