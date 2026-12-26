"""REST routes: payload validation, top_k bound, and domain-exception -> HTTP status mapping."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Annotated, Final, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field

from api.config import ApiSettings, get_api_settings
from rag.errors import (
    ContractValidationError,
    CorpusNotFoundError,
    DimensionMismatchError,
    DocumentParseError,
    IndexNotReadyError,
    ModelProviderError,
)
from rag.pipeline.engine import RagEngine
from rag.schemas import IngestReport, QueryResponse

router = APIRouter(prefix="/api/v1")

# Ordered: the first matching exception type wins.
_QUERY_ERRORS: Final[Mapping[type[Exception], int]] = {
    ContractValidationError: status.HTTP_502_BAD_GATEWAY,
    IndexNotReadyError: status.HTTP_503_SERVICE_UNAVAILABLE,
    DimensionMismatchError: status.HTTP_503_SERVICE_UNAVAILABLE,
    ModelProviderError: status.HTTP_503_SERVICE_UNAVAILABLE,
    NotImplementedError: status.HTTP_503_SERVICE_UNAVAILABLE,
    ValueError: status.HTTP_400_BAD_REQUEST,
}
_INGEST_ERRORS: Final[Mapping[type[Exception], int]] = {
    CorpusNotFoundError: status.HTTP_404_NOT_FOUND,
    DocumentParseError: status.HTTP_500_INTERNAL_SERVER_ERROR,
    DimensionMismatchError: status.HTTP_500_INTERNAL_SERVER_ERROR,
    ModelProviderError: status.HTTP_500_INTERNAL_SERVER_ERROR,
    NotImplementedError: status.HTTP_500_INTERNAL_SERVER_ERROR,
    ValueError: status.HTTP_500_INTERNAL_SERVER_ERROR,
    OSError: status.HTTP_500_INTERNAL_SERVER_ERROR,
}


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    top_k: int | None = Field(default=None, ge=1)


class IngestRequest(BaseModel):
    # Corpus location is read strictly from rag/config.py; client paths are rejected.
    model_config = ConfigDict(extra="forbid")

    rebuild: bool = False


class HealthResponse(BaseModel):
    status: Literal["ok"]
    app_env: str
    indexed_chunks: int


def get_engine(request: Request) -> RagEngine:
    engine: RagEngine | None = getattr(request.app.state, "engine", None)
    if engine is None:
        detail = getattr(request.app.state, "startup_error", None) or "Engine is not initialized."
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=detail)
    return engine


@contextmanager
def _translate_errors(mapping: Mapping[type[Exception], int]) -> Iterator[None]:
    try:
        yield
    except tuple(mapping) as exc:
        code = next(code for exc_type, code in mapping.items() if isinstance(exc, exc_type))
        raise HTTPException(status_code=code, detail=f"{type(exc).__name__}: {exc}") from exc


@router.post("/query", response_model=QueryResponse)
def query(
    payload: QueryRequest,
    engine: Annotated[RagEngine, Depends(get_engine)],
    settings: Annotated[ApiSettings, Depends(get_api_settings)],
) -> QueryResponse:
    if not payload.query.strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Query must not be blank.")
    if payload.top_k is not None and payload.top_k > settings.api_max_top_k:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"top_k must be <= {settings.api_max_top_k}.",
        )
    with _translate_errors(_QUERY_ERRORS):
        return engine.query(payload.query, payload.top_k)


@router.post("/ingest", response_model=IngestReport)
def ingest(
    engine: Annotated[RagEngine, Depends(get_engine)],
    payload: IngestRequest | None = None,
) -> IngestReport:
    with _translate_errors(_INGEST_ERRORS):
        return engine.ingest(rebuild=(payload or IngestRequest()).rebuild)


@router.get("/health", response_model=HealthResponse)
def health(engine: Annotated[RagEngine, Depends(get_engine)]) -> HealthResponse:
    return HealthResponse(status="ok", app_env=engine.app_env, indexed_chunks=engine.indexed_chunks)
