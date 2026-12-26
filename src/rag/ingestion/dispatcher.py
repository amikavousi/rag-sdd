"""Strategy + Factory dispatcher: corpus discovery and per-extension parser routing."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final

from rag.errors import CorpusNotFoundError, UnsupportedFormatError
from rag.ingestion.csv_parser import parse_csv
from rag.ingestion.docx_parser import parse_docx
from rag.ingestion.metadata import extract_header_lines, infer_metadata
from rag.ingestion.pdf_parser import parse_pdf
from rag.ingestion.txt_parser import parse_txt
from rag.schemas import Block, RawDocument

logger = logging.getLogger(__name__)

type ParserFn = Callable[[Path], list[Block]]

DEFAULT_PARSERS: Final[Mapping[str, ParserFn]] = MappingProxyType(
    {".docx": parse_docx, ".csv": parse_csv, ".txt": parse_txt, ".pdf": parse_pdf}
)
# Hidden files (".*", which includes AppleDouble "._*") and Office lock files ("~$*").
IGNORED_NAME_PREFIXES: Final[tuple[str, ...]] = (".", "~$")


class IngestionDispatcher:
    """Routes each file to the parser registered for its extension."""

    def __init__(self, registry: Mapping[str, ParserFn] = DEFAULT_PARSERS) -> None:
        self._registry: Mapping[str, ParserFn] = MappingProxyType(dict(registry))

    def discover(self, corpus_dir: Path) -> list[Path]:
        """List supported files recursively in deterministic (sorted) order."""
        selected: list[Path] = []
        for path in sorted(corpus_dir.rglob("*"), key=lambda item: item.relative_to(corpus_dir).as_posix()):
            relative = path.relative_to(corpus_dir)
            if not path.is_file() or _is_ignored(relative):
                continue
            if path.suffix.lower() not in self._registry:
                logger.warning("Skipping unsupported file: %s", relative.as_posix())
                continue
            selected.append(path)
        return selected

    def load_corpus(self, corpus_dir: Path) -> list[RawDocument]:
        if not corpus_dir.is_dir():
            raise CorpusNotFoundError(f"Corpus directory not found: {corpus_dir}")
        documents: list[RawDocument] = []
        for file_path in self.discover(corpus_dir):
            source_file = file_path.relative_to(corpus_dir).as_posix()
            try:
                documents.append(self._parse(file_path, source_file))
            except NotImplementedError as exc:
                logger.warning("Skipping %s: %s", source_file, exc)
        if not documents:
            raise CorpusNotFoundError(f"No supported documents found in {corpus_dir}")
        logger.info("Loaded %d documents from %s", len(documents), corpus_dir)
        return documents

    def parse_file(self, file_path: Path) -> RawDocument:
        return self._parse(file_path, file_path.name)

    def _parse(self, file_path: Path, source_file: str) -> RawDocument:
        extension = file_path.suffix.lower()
        parser = self._registry.get(extension)
        if parser is None:
            raise UnsupportedFormatError(f"No parser registered for '{extension}' ({file_path.name}).")
        blocks = parser(file_path)
        metadata = infer_metadata(
            source_file=source_file,
            stem=file_path.stem,
            extension=extension,
            header_lines=extract_header_lines(blocks),
        )
        return RawDocument(metadata=metadata, blocks=blocks)


def _is_ignored(relative_path: Path) -> bool:
    return any(part.startswith(IGNORED_NAME_PREFIXES) for part in relative_path.parts)


_DEFAULT_DISPATCHER: Final[IngestionDispatcher] = IngestionDispatcher()


def load_corpus(corpus_dir: Path) -> list[RawDocument]:
    return _DEFAULT_DISPATCHER.load_corpus(corpus_dir)


def parse_file(file_path: Path) -> RawDocument:
    return _DEFAULT_DISPATCHER.parse_file(file_path)
