"""Engine facade and composition root consumed by the CLI and the HTTP transport."""

from __future__ import annotations

import threading

from models.config import get_model_settings
from models.factory import create_embedding_provider, create_llm_provider
from rag.chunking.chunker import DocumentChunker
from rag.config import get_rag_settings
from rag.pipeline.indexing import CorpusIndexer
from rag.pipeline.query import QueryPipeline
from rag.retrieval.hybrid import HybridRetriever
from rag.schemas import IngestReport, QueryResponse, RetrievedChunk
from rag.vectorize.service import VectorizeService, create_vectorize_service


class RagEngine:
    """Single entry point exposing ingestion, querying and index status."""

    def __init__(
        self,
        *,
        indexer: CorpusIndexer,
        pipeline: QueryPipeline,
        retriever: HybridRetriever,
        vectorize: VectorizeService,
        app_env: str,
    ) -> None:
        self._indexer = indexer
        self._pipeline = pipeline
        self._retriever = retriever
        self._vectorize = vectorize
        self._app_env = app_env
        self._index_lock = threading.Lock()

    @property
    def app_env(self) -> str:
        return self._app_env

    @property
    def indexed_chunks(self) -> int:
        return self._vectorize.size

    def load_existing_index(self) -> bool:
        """Load a persisted index if present; ``False`` when ingestion is still required."""
        with self._index_lock:
            loaded = self._vectorize.load()
            self._retriever.refresh()
            return loaded

    def ingest(self, rebuild: bool = False) -> IngestReport:
        with self._index_lock:
            report = self._indexer.build(rebuild=rebuild)
            self._retriever.refresh()
            return report

    def query(self, query: str, top_k: int | None = None) -> QueryResponse:
        return self._pipeline.answer(query, top_k)

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        return self._pipeline.retrieve(query, top_k)


def build_engine() -> RagEngine:
    """Wire settings, providers and services (raises on invalid config or privacy violation)."""
    model_settings = get_model_settings()
    rag_settings = get_rag_settings()
    vectorize = create_vectorize_service(create_embedding_provider(model_settings))
    retriever = HybridRetriever(vectorize)
    chunker = DocumentChunker(rag_settings.rag_chunk_max_chars, rag_settings.rag_chunk_overlap)
    return RagEngine(
        indexer=CorpusIndexer(rag_settings.corpus_dir, chunker, vectorize),
        pipeline=QueryPipeline(retriever, create_llm_provider(model_settings), rag_settings),
        retriever=retriever,
        vectorize=vectorize,
        app_env=model_settings.app_env,
    )
