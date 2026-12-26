from __future__ import annotations

from rag.preprocessing.footnotes import resolve_inline_footnotes
from rag.preprocessing.service import preprocess_document
from rag.schemas import Block, RawDocument

from tests.unit.fakes import make_metadata


def test_inlines_marker_with_matching_definition_and_drops_definition() -> None:
    blocks = [
        Block(kind="paragraph", text="Clause X applies.[1]"),
        Block(kind="footnote", key="1", text="Only for residents."),
    ]
    assert resolve_inline_footnotes(blocks) == [
        Block(kind="paragraph", text="Clause X applies. (Footnote 1: Only for residents.)")
    ]


def test_resolves_markers_inside_table_rows() -> None:
    blocks = [
        Block(kind="table_row", key="code: A", text="code: A | fee: 0 [2]"),
        Block(kind="footnote", key="2", text="Waived for staff."),
    ]
    assert resolve_inline_footnotes(blocks)[0].text == "code: A | fee: 0 (Footnote 2: Waived for staff.)"


def test_keeps_unmatched_markers_and_unreferenced_definitions() -> None:
    blocks = [
        Block(kind="paragraph", text="See note [7]."),
        Block(kind="footnote", key="1", text="Orphan definition."),
    ]
    assert resolve_inline_footnotes(blocks) == blocks


def test_preprocessing_normalizes_digits_before_resolving_footnotes() -> None:
    raw = RawDocument(
        metadata=make_metadata(doc_id="۱۲/۳۴"),
        blocks=[
            Block(kind="paragraph", text="ماده ۱- متن اصلی.[۱]"),
            Block(kind="footnote", key="۱", text="شرط تكميلي."),
        ],
    )
    document = preprocess_document(raw)
    assert document.metadata.doc_id == "12/34"
    assert [block.text for block in document.blocks] == ["ماده 1- متن اصلی. (Footnote 1: شرط تکمیلی.)"]
    assert document.blocks[0].section == "ماده 1"
