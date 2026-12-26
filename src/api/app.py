"""FastAPI application factory.

Run (from rag/):  PYTHONPATH=src .venv/bin/uvicorn api.app:app --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.config import get_api_settings
from api.routes import router
from rag.errors import ModelProviderError, RagError
from rag.pipeline.engine import RagEngine, build_engine

logger = logging.getLogger(__name__)


def create_app(engine_factory: Callable[[], RagEngine] = build_engine) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.engine = None
        app.state.startup_error = None
        try:
            engine = engine_factory()
            if not engine.load_existing_index():
                logger.warning("No persisted index found; call POST /api/v1/ingest first.")
            app.state.engine = engine
        except (RagError, ModelProviderError, ValueError, OSError) as exc:
            # Degraded mode: every endpoint answers 503 with the startup reason.
            logger.error("Engine initialization failed: %s: %s", type(exc).__name__, exc)
            app.state.startup_error = f"{type(exc).__name__}: {exc}"
        yield

    application = FastAPI(
        title="Banking Regulatory Compliance Assistant",
        version="1.1.0",
        lifespan=lifespan,
    )
    application.include_router(router)
    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    settings = get_api_settings()
    uvicorn.run(app, host=settings.api_host, port=settings.api_port)
