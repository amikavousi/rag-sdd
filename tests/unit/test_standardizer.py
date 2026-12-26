from __future__ import annotations

from rag.preprocessing.standardizer import (
    DEFAULT_SECTION,
    detect_section_label,
    standardize_document_blocks,
)
from rag.schemas import Block


def test_detects_generic_legal_markers() -> None:
    assert detect_section_label("ماده 4- متن") == "ماده 4"
    assert detect_section_label("▪ بند 2 (عنوان): متن") == "بند 2"
    assert detect_section_label("تبصره 2 ماده 9 (مهم)- متن") == "تبصره 2 ماده 9"
    assert detect_section_label("فصل اول: تعاریف") == "فصل اول"
    assert detect_section_label("فصل دوم - عنوان\nماده 3- متن") == "ماده 3"
    assert detect_section_label("سوال 3: پرسش؟\nپاسخ: ...") == "سوال 3"
    assert detect_section_label("▪ 1. اصلاح مورد: متن") == "1. اصلاح مورد"
    assert detect_section_label("عنوان کوتاه:\nمتن بعدی") == "عنوان کوتاه"
    assert detect_section_label("متن عادی بدون نشانگر") is None


def test_sections_are_inherited_and_table_rows_use_row_key() -> None:
    blocks = [
        Block(kind="paragraph", text="متن آغازین"),
        Block(kind="paragraph", text="ماده 2- حکم اصلی"),
        Block(kind="paragraph", text="ادامه حکم"),
        Block(kind="table_row", key="کد: A1", text="کد: A1 | مبلغ: 10"),
        Block(kind="paragraph", text="ادامه پس از جدول"),
        Block(kind="footnote", key="4", text="پاورقی آزاد"),
    ]
    sections = [block.section for block in standardize_document_blocks(blocks)]
    assert sections == [DEFAULT_SECTION, "ماده 2", "ماده 2", "کد: A1", "ماده 2", "Footnote 4"]


def test_drops_decoration_lines_and_orphan_headings() -> None:
    blocks = [
        Block(kind="paragraph", text="ماده 1- متن"),
        Block(kind="paragraph", text="===========\n-----------"),
        Block(kind="paragraph", text="----------\nعنوان بی‌محتوا:"),
        Block(kind="paragraph", text="ماده 2- متن دوم"),
    ]
    texts = [block.text for block in standardize_document_blocks(blocks)]
    assert texts == ["ماده 1- متن", "ماده 2- متن دوم"]


def test_keeps_heading_that_introduces_content() -> None:
    blocks = [
        Block(kind="paragraph", text="نکته مهم:"),
        Block(kind="paragraph", text="متن نکته"),
    ]
    result = standardize_document_blocks(blocks)
    assert [(block.text, block.section) for block in result] == [
        ("نکته مهم:", "نکته مهم"),
        ("متن نکته", "نکته مهم"),
    ]
