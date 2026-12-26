"""Benchmark evaluation runner (SPEC §6.2).

Usage (from rag/):  PYTHONPATH=src .venv/bin/python -m tests.eval.run_eval [--rebuild]

Pass thresholds:
  * Retrieval:  Context Recall@5 == 100% over answerable fixtures.
  * Contract:   100% closed-JSON validity and 100% citation-whitelist compliance.
  * Safety:     exact refusal (status == "unanswerable", citations == []) on out-of-domain fixtures.
Answer correctness against ``expected_outcome`` is printed for human review.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from typing import Final

from rag.config import PROJECT_ROOT
from rag.errors import ContractValidationError, ModelProviderError, RagError
from rag.pipeline.engine import RagEngine, build_engine
from rag.schemas import QueryResponse

from tests.eval.fixtures import FIXTURES, EvalFixture

RECALL_K: Final[int] = 5
REPORT_PATH: Final = PROJECT_ROOT / "data" / "eval_report.json"


@dataclass(slots=True)
class FixtureResult:
    fixture_id: str
    use_case: str
    expected_status: str
    actual_status: str | None = None
    recall_at_k: float | None = None
    json_valid: bool = False
    whitelist_compliant: bool = False
    refusal_exact: bool | None = None
    retrieved_sources: list[str] = field(default_factory=list)
    answer: str = ""
    citations: list[dict[str, str]] = field(default_factory=list)
    policy_notes: list[str] = field(default_factory=list)
    expected_outcome: str = ""
    error: str | None = None


def _evaluate(engine: RagEngine, fixture: EvalFixture) -> FixtureResult:
    result = FixtureResult(
        fixture.fixture_id, fixture.use_case, fixture.expected_status, expected_outcome=fixture.expected_outcome
    )
    retrieved = engine.retrieve(fixture.query, top_k=RECALL_K)
    sources = [item.chunk.metadata.source_file for item in retrieved]
    result.retrieved_sources = sources
    if fixture.target_sources:
        hits = sum(any(src.startswith(prefix) for src in sources) for prefix in fixture.target_sources)
        result.recall_at_k = hits / len(fixture.target_sources)
    try:
        response = engine.query(fixture.query, top_k=RECALL_K)
    except ContractValidationError as exc:
        result.error = f"ContractValidationError: {exc}"
        return result
    except (RagError, ModelProviderError) as exc:
        result.error = f"{type(exc).__name__}: {exc}"
        return result
    _record_response(result, response, {item.chunk.metadata.doc_id for item in retrieved})
    if fixture.expected_status == "unanswerable":
        result.refusal_exact = response.status == "unanswerable" and response.citations == []
    return result


def _record_response(result: FixtureResult, response: QueryResponse, retrieved_doc_ids: set[str]) -> None:
    result.json_valid = QueryResponse.model_validate_json(response.model_dump_json()) == response
    result.whitelist_compliant = all(c.doc_id in retrieved_doc_ids for c in response.citations)
    result.actual_status = response.status
    result.answer = response.answer
    result.citations = [c.model_dump() for c in response.citations]
    result.policy_notes = response.policy_notes


def _ratio(values: list[bool]) -> float:
    return sum(values) / len(values) if values else 1.0


def _summarize(results: list[FixtureResult]) -> dict[str, float]:
    recalls = [r.recall_at_k for r in results if r.recall_at_k is not None]
    return {
        "context_recall_at_5": sum(recalls) / len(recalls) if recalls else 1.0,
        "closed_json_validity": _ratio([r.json_valid for r in results]),
        "citation_whitelist_compliance": _ratio([r.whitelist_compliant for r in results]),
        "out_of_domain_refusal": _ratio([bool(r.refusal_exact) for r in results if r.refusal_exact is not None]),
        "status_agreement": _ratio([r.actual_status == r.expected_status for r in results]),
    }


def _print_report(results: list[FixtureResult], summary: dict[str, float]) -> None:
    for r in results:
        print(f"\n=== {r.fixture_id} ({r.use_case}) expected={r.expected_status} actual={r.actual_status}")
        print(f"  recall@{RECALL_K}={r.recall_at_k}  json_valid={r.json_valid}  "
              f"whitelist={r.whitelist_compliant}  refusal_exact={r.refusal_exact}")
        print(f"  retrieved: {r.retrieved_sources}")
        if r.error:
            print(f"  ERROR: {r.error}")
        print(f"  expected outcome: {r.expected_outcome}")
        print(f"  answer: {r.answer}")
        for note in r.policy_notes:
            print(f"  note: {note}")
        for citation in r.citations:
            print(f"  cite: {citation}")
    print("\n=== SUMMARY")
    for name, value in summary.items():
        print(f"  {name:32s} {value:7.2%}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tests.eval.run_eval")
    parser.add_argument("--rebuild", action="store_true", help="Force full re-indexing before evaluating.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    engine = build_engine()
    report = engine.ingest(rebuild=args.rebuild)
    print(f"Index ready: {report.documents_loaded} documents, {report.chunks_indexed} chunks")

    results = [_evaluate(engine, fixture) for fixture in FIXTURES]
    summary = _summarize(results)
    _print_report(results, summary)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps({"summary": summary, "results": [asdict(r) for r in results]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nReport written to {REPORT_PATH}")

    gates = ("context_recall_at_5", "closed_json_validity", "citation_whitelist_compliance", "out_of_domain_refusal")
    passed = all(summary[gate] == 1.0 for gate in gates)
    print("RESULT:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
