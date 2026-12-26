from __future__ import annotations

import logging
from pathlib import Path

import pytest
from docx import Document

from rag.errors import CorpusNotFoundError, UnsupportedFormatError
from rag.ingestion.dispatcher import IngestionDispatcher, load_corpus, parse_file
from rag.ingestion.metadata import infer_authority_level

TXT_SAMPLE = (
    "اداره کل نمونه - ابلاغیه آزمایشی\n"
    "شماره ابلاغیه: 12/345   تاریخ: 1402/01/15\n"
    "\n"
    "ماده 1- متن نمونه.[1]\n"
    "ادامه ماده.\n"
    "\n"
    "[1] توضیح پاورقی.\n"
)


def test_csv_rows_become_column_keyed_blocks(tmp_path: Path) -> None:
    path = tmp_path / "fees_1405.csv"
    path.write_text("\ufeffa,b,c\r\n1,,x\r\n\r\n2,y,z\r\n", encoding="utf-8")
    document = parse_file(path)
    assert [(b.kind, b.key, b.text) for b in document.blocks] == [
        ("table_row", "a: 1", "a: 1 | c: x"),
        ("table_row", "a: 2", "a: 2 | b: y | c: z"),
    ]
    assert document.metadata.doc_id == "fees_1405"
    assert document.metadata.effective_date == "1405"
    assert document.metadata.authority_level == "tabular_schedule"
    assert document.metadata.issuer == "unknown"


def test_txt_blocks_footnotes_and_header_metadata(tmp_path: Path) -> None:
    path = tmp_path / "sample.txt"
    path.write_text(TXT_SAMPLE, encoding="utf-8")
    document = parse_file(path)
    assert [(b.kind, b.key) for b in document.blocks] == [("paragraph", ""), ("paragraph", ""), ("footnote", "1")]
    assert document.blocks[1].text == "ماده 1- متن نمونه.[1]\nادامه ماده."
    assert document.blocks[2].text == "توضیح پاورقی."
    metadata = document.metadata
    assert (metadata.doc_id, metadata.effective_date, metadata.issuer) == ("12/345", "1402/01/15", "اداره کل نمونه")
    assert metadata.authority_level == "official_circular"
    assert metadata.source_file == "sample.txt"


def test_docx_paragraphs_data_tables_and_layout_tables(tmp_path: Path) -> None:
    document = Document()
    layout = document.add_table(rows=1, cols=1)
    layout.cell(0, 0).text = "سازمان نمونه — بخشنامه آزمایشی"
    layout.cell(0, 0).add_paragraph("شماره بخشنامه: ۰۷/۱۱۱")
    document.add_paragraph("ماده ۱- متن ماده.")
    data = document.add_table(rows=2, cols=2)
    data.cell(0, 0).text, data.cell(0, 1).text = "ستون الف", "ستون ب"
    data.cell(1, 0).text, data.cell(1, 1).text = "مقدار ۱", "مقدار ۲"
    path = tmp_path / "circular.docx"
    document.save(str(path))

    parsed = parse_file(path)
    assert [(b.kind, b.text) for b in parsed.blocks] == [
        ("paragraph", "سازمان نمونه — بخشنامه آزمایشی"),
        ("paragraph", "شماره بخشنامه: ۰۷/۱۱۱"),
        ("paragraph", "ماده ۱- متن ماده."),
        ("table_row", "ستون الف: مقدار ۱ | ستون ب: مقدار ۲"),
    ]
    assert parsed.metadata.doc_id == "۰۷/۱۱۱"
    assert parsed.metadata.issuer == "سازمان نمونه"


def test_discovery_ignores_hidden_lock_and_unsupported_files(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    for name in ("b.txt", "a.csv", ".hidden.txt", "._a.docx", "~$lock.docx", "sheet.xlsx"):
        (tmp_path / name).write_text("x,y\n1,2\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.txt").write_text("متن", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        discovered = IngestionDispatcher().discover(tmp_path)
    assert [p.relative_to(tmp_path).as_posix() for p in discovered] == ["a.csv", "b.txt", "sub/c.txt"]
    assert "sheet.xlsx" in caplog.text


def test_load_corpus_skips_todo_pdf_and_uses_relative_source_files(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("متن", encoding="utf-8")
    (tmp_path / "b.pdf").write_bytes(b"%PDF-1.4")
    documents = load_corpus(tmp_path)
    assert [d.metadata.source_file for d in documents] == ["a.txt"]


def test_corpus_not_found_errors(tmp_path: Path) -> None:
    with pytest.raises(CorpusNotFoundError):
        load_corpus(tmp_path / "missing")
    (tmp_path / "only.xlsx").write_bytes(b"")
    with pytest.raises(CorpusNotFoundError):
        load_corpus(tmp_path)


def test_single_file_unsupported_format(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedFormatError):
        parse_file(tmp_path / "table.xlsx")


@pytest.mark.parametrize(
    ("title", "header", "extension", "numbered", "expected"),
    [
        ("یادداشت پرسش و پاسخ", "", ".txt", False, "informal_note"),
        ("ضوابط", "بخشنامه داخلی بانک", ".docx", True, "internal_directive"),
        ("داده", "", ".csv", False, "tabular_schedule"),
        ("اصلاحیه بخشنامه", "", ".docx", True, "official_amendment"),
        ("بخشنامه", "", ".docx", True, "official_circular"),
        ("متن بدون شماره", "", ".txt", False, "informal_note"),
    ],
)
def test_generic_authority_classification(
    title: str, header: str, extension: str, numbered: bool, expected: str
) -> None:
    assert (
        infer_authority_level(title=title, header=header, extension=extension, has_doc_number=numbered)
        == expected
    )
