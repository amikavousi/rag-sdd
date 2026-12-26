"""Command-line entry point.

Usage (from rag/):
    PYTHONPATH=src .venv/bin/python -m rag.pipeline.cli --ingest [--rebuild]
    PYTHONPATH=src .venv/bin/python -m rag.pipeline.cli --query "<question>" [--top-k N]
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from rag.errors import ModelProviderError, RagError
from rag.pipeline.engine import build_engine

logger = logging.getLogger("rag.cli")


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m rag.pipeline.cli",
        description="Banking Regulatory Compliance Assistant — ingestion and query CLI.",
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--ingest", action="store_true", help="Build (or load) the index from CORPUS_DIR.")
    action.add_argument("--query", help="Answer one question against the persisted index.")
    parser.add_argument("--rebuild", action="store_true", help="With --ingest: force full re-indexing.")
    parser.add_argument("--top-k", type=int, default=None, help="Override RAG_TOP_K for --query.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        engine = build_engine()
        if args.ingest:
            result = engine.ingest(rebuild=args.rebuild)
        else:
            engine.load_existing_index()
            result = engine.query(args.query, args.top_k)
    except (RagError, ModelProviderError, NotImplementedError, ValueError, OSError) as exc:
        logger.error("%s: %s", type(exc).__name__, exc)
        return 1
    sys.stdout.write(result.model_dump_json(indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
