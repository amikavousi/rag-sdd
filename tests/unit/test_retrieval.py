from __future__ import annotations

from pathlib import Path

import pytest

from rag.errors import IndexNotReadyError
from rag.retrieval.bm25 import BM25Index, analyze_tokens, stem_persian, tokenize
from rag.retrieval.fusion import (
    AUTHORITY_WEIGHTS,
    RRF_K,
    apply_authority_weights,
    apply_cross_reference_boost,
    apply_document_diversity,
    extract_cross_references,
    reciprocal_rank_fusion,
)
from rag.retrieval.hybrid import HybridRetriever
from rag.vectorize.numpy_store import NumpyVectorStore
from rag.vectorize.service import VectorizeService

from tests.unit.fakes import FakeEmbeddingProvider, make_chunk


def test_tokenize_splits_on_zwnj_and_punctuation() -> None:
    assert tokenize("کارت\u200cبه\u200cکارت: ABC-12") == ["کارت", "به", "کارت", "abc", "12"]


def test_persian_light_stemming_and_stopword_filtering() -> None:
    assert stem_persian("ساتنای") == "ساتنا"
    assert stem_persian("تکلیفی") == "تکلیف"
    assert stem_persian("مشتریان") == stem_persian("مشتری")
    assert stem_persian("حسابها") == "حساب"
    assert analyze_tokens("و در ساتنای غیرحضوری چه تکلیفی است") == [
        "ساتنا",
        stem_persian("غیرحضوری"),
        "تکلیف",
    ]


def test_bm25_matches_inflected_persian_forms() -> None:
    index = BM25Index([("d1", "تکلیف ثبت بابت در سامانه ساتنا"), ("d2", "نرخ سود سپرده")])
    results = index.search("ساتنای غیرحضوری چه تکلیفی دارد", top_k=5)
    assert [doc_id for doc_id, _ in results] == ["d1"]


def test_bm25_ranks_matching_documents_and_skips_zero_scores() -> None:
    index = BM25Index([("d1", "سقف انتقال وجه"), ("d2", "نرخ سود سپرده"), ("d3", "انتقال وجه پایا سقف روزانه")])
    results = index.search("سقف انتقال", top_k=5)
    assert {doc_id for doc_id, _ in results} == {"d1", "d3"}
    assert results[0][0] == "d1"  # shorter document wins on equal term frequency
    assert index.search("واژه ناموجود", top_k=5) == []


def test_reciprocal_rank_fusion_formula() -> None:
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]])
    assert fused["a"] == pytest.approx(1 / (RRF_K + 1))
    assert fused["b"] == pytest.approx(1 / (RRF_K + 2) + 1 / (RRF_K + 1))
    assert fused["c"] == pytest.approx(1 / (RRF_K + 2))


def test_authority_weighting_prefers_official_over_informal() -> None:
    weighted = apply_authority_weights(
        {"official": 0.5, "informal": 0.5}, {"official": "official_amendment", "informal": "informal_note"}
    )
    assert weighted["official"] > weighted["informal"]
    assert AUTHORITY_WEIGHTS["official_circular"] > AUTHORITY_WEIGHTS["informal_note"]


def test_document_diversity_decays_repeated_chunks_from_same_doc() -> None:
    scores = {"a1": 1.0, "a2": 0.99, "a3": 0.98, "b1": 0.90}
    doc_by_id = {"a1": "A", "a2": "A", "a3": "A", "b1": "B"}
    adjusted = apply_document_diversity(scores, doc_by_id)
    assert adjusted["a1"] == pytest.approx(1.0)
    assert adjusted["a2"] > adjusted["b1"] > adjusted["a3"]


def test_extract_cross_references_matches_only_other_indexed_doc_ids() -> None:
    chunks = [
        make_chunk("c1", "مطابق بخشنامه 03/999 و نه 03/9990 و 01/111", doc_id="01/111"),
        make_chunk("c2", "متن سند دوم", doc_id="03/999"),
        make_chunk("c3", "متن سند سوم", doc_id="03/9990"),
    ]
    refs = extract_cross_references(chunks)
    assert refs == {"c1": ("03/999", "03/9990")}


def test_cross_reference_boost_promotes_best_substantive_chunk_of_cited_doc() -> None:
    scores = {"a1": 0.032, "a2": 0.030, "b_pre": 0.029, "b_art": 0.028}
    doc_by_id = {"a1": "DOC-A", "a2": "DOC-A", "b_pre": "DOC-B", "b_art": "DOC-B"}
    refs = {"a1": ("DOC-B",)}
    boosted = apply_cross_reference_boost(
        scores, top_k=2, doc_by_id=doc_by_id, references_by_chunk=refs, preamble_ids=frozenset({"b_pre"})
    )
    assert boosted["b_art"] > scores["b_art"]
    assert boosted["b_pre"] == scores["b_pre"]
    assert boosted["b_art"] > boosted["a2"]


def test_hybrid_retriever_requires_refresh_and_returns_bounded_scores(tmp_path: Path) -> None:
    vectorize = VectorizeService(FakeEmbeddingProvider(), NumpyVectorStore(tmp_path))
    retriever = HybridRetriever(vectorize)
    with pytest.raises(IndexNotReadyError):
        retriever.retrieve("query", top_k=2)

    vectorize.index(
        [
            make_chunk("faq", "سقف انتقال روزانه", doc_id="FAQ", authority_level="informal_note"),
            make_chunk("official", "سقف انتقال روزانه", doc_id="C-1", authority_level="official_amendment"),
            make_chunk("other", "نرخ سود سپرده", doc_id="C-2"),
        ]
    )
    retriever.refresh()
    results = retriever.retrieve("سقف انتقال روزانه", top_k=2)
    assert [item.chunk.chunk_id for item in results] == ["official", "faq"]
    assert all(0.0 <= item.relevance_score <= 1.0 for item in results)
    assert results[0].rrf_score > results[1].rrf_score
