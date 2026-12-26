from __future__ import annotations

import pytest

from rag.chunking.chunker import DocumentChunker
from rag.chunking.header import prepend_metadata_header
from rag.schemas import NormalizedBlock, NormalizedDocument

from tests.unit.fakes import make_metadata


def _document(*blocks: NormalizedBlock) -> NormalizedDocument:
    return NormalizedDocument(metadata=make_metadata(doc_id="12/34", source_file="d.txt"), blocks=list(blocks))


def test_metadata_header_format() -> None:
    header = prepend_metadata_header("متن", make_metadata(doc_id="12/34"))
    assert header == "[doc=12/34 | date=1400/01/01 | issuer=Issuer | authority=official_circular] متن"


def test_merges_same_section_prose_and_prepends_header() -> None:
    chunker = DocumentChunker(max_chars=200, overlap=20)
    chunks = chunker.chunk(
        _document(
            NormalizedBlock(kind="paragraph", text="ماده 1- الف", section="ماده 1"),
            NormalizedBlock(kind="paragraph", text="ادامه", section="ماده 1"),
            NormalizedBlock(kind="paragraph", text="ماده 2- ب", section="ماده 2"),
        )
    )
    assert [(c.section, c.text) for c in chunks] == [("ماده 1", "ماده 1- الف\n\nادامه"), ("ماده 2", "ماده 2- ب")]
    assert all(c.enriched_text.startswith("[doc=12/34 | ") for c in chunks)
    assert [c.chunk_id for c in chunks] == ["d.txt#0000", "d.txt#0001"]


def test_table_rows_stay_intact_and_separate() -> None:
    row_a = "کد: A | شرح: اول | مبلغ: 100"
    row_b = "کد: B | شرح: دوم | مبلغ: 200"
    chunker = DocumentChunker(max_chars=100, overlap=10)
    chunks = chunker.chunk(
        _document(
            NormalizedBlock(kind="table_row", text=row_a, section="کد: A"),
            NormalizedBlock(kind="table_row", text=row_b, section="کد: B"),
        )
    )
    assert [c.text for c in chunks] == [row_a, row_b]


def test_long_text_is_split_within_bounds() -> None:
    long_text = " ".join(f"واژه{i}" for i in range(200))
    chunker = DocumentChunker(max_chars=120, overlap=20)
    chunks = chunker.chunk(_document(NormalizedBlock(kind="paragraph", text=long_text, section="ماده 9")))
    assert len(chunks) > 1
    assert all(len(c.text) <= 120 for c in chunks)
    assert all(c.section == "ماده 9" for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


@pytest.mark.parametrize(("max_chars", "overlap"), [(100, 100), (100, 150), (0, 0), (100, -1)])
def test_rejects_invalid_bounds(max_chars: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        DocumentChunker(max_chars=max_chars, overlap=overlap)
