"""Batch indexing orchestration: load corpus -> preprocess -> chunk -> vectorize."""

from __future__ import annotations

import logging
from pathlib import Path

from rag.chunking.chunker import DocumentChunker
from rag.errors import DocumentParseError
from rag.ingestion.dispatcher import IngestionDispatcher
from rag.preprocessing.service import preprocess_document
from rag.schemas import IngestReport
from rag.vectorize.service import VectorizeService

logger = logging.getLogger(__name__)


class CorpusIndexer:
    def __init__(
        self,
        corpus_dir: Path,
        chunker: DocumentChunker,
        vectorize: VectorizeService,
        dispatcher: IngestionDispatcher | None = None,
    ) -> None:
        self._corpus_dir = corpus_dir
        self._chunker = chunker
        self._vectorize = vectorize
        self._dispatcher = dispatcher or IngestionDispatcher()

    def build(self, rebuild: bool = False) -> IngestReport:
        """Reuse a persisted index unless ``rebuild``; otherwise fully re-index the corpus."""
        if not rebuild and self._vectorize.load():
            logger.info("Loaded persisted index (%d chunks); pass rebuild=True to re-index.", self._vectorize.size)
            return self._report_existing()
        documents = [preprocess_document(raw) for raw in self._dispatcher.load_corpus(self._corpus_dir)]
        chunks = [chunk for document in documents for chunk in self._chunker.chunk(document)]
        if not chunks:
            raise DocumentParseError(f"Corpus at {self._corpus_dir} produced no indexable content.")
        indexed = self._vectorize.index(chunks)
        logger.info("Indexed %d chunks from %d documents.", indexed, len(documents))
        return IngestReport(documents_loaded=len(documents), chunks_indexed=indexed)

    def _report_existing(self) -> IngestReport:
        chunks = self._vectorize.chunks
        return IngestReport(
            documents_loaded=len({chunk.metadata.source_file for chunk in chunks}),
            chunks_indexed=len(chunks),
        )
