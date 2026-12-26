from __future__ import annotations

from rag.preprocessing.normalizer import canonicalize_query, normalize_persian_text


def test_unifies_arabic_script_variants() -> None:
    assert normalize_persian_text("علي كتاب مدرسة") == "علی کتاب مدرسه"


def test_converts_digit_scripts_without_changing_values() -> None:
    assert normalize_persian_text("۱۰,۰۰۰ و ٧٨٩ و ۱۲٬۵۰۰ و ۰٫۰۱") == "10,000 و 789 و 12,500 و 0.01"


def test_removes_bom_bidi_marks_and_tatweel() -> None:
    assert normalize_persian_text("\ufeffسـلام\u200f دنیا\u202c") == "سلام دنیا"


def test_canonicalizes_zwnj() -> None:
    assert normalize_persian_text("می\u200c\u200cشود") == "می\u200cشود"
    assert normalize_persian_text("کتاب \u200c ها") == "کتاب ها"
    assert normalize_persian_text("\u200cآغاز") == "آغاز"


def test_preserves_line_structure_and_collapses_whitespace() -> None:
    assert normalize_persian_text("خط ۱   الف\r\n\r\n\r\n\r\nخط ۲\t") == "خط 1 الف\n\nخط 2"


def test_preserves_section_markers_and_brackets() -> None:
    assert normalize_persian_text("تبصره ۲ ماده ۹- متن [۳]") == "تبصره 2 ماده 9- متن [3]"


def test_query_canonicalization_is_identical_to_document_canonicalization() -> None:
    raw = "سقف كارت\u200cبه\u200cكارت ۵ ميليون"
    assert canonicalize_query(raw) == normalize_persian_text(raw) == "سقف کارت\u200cبه\u200cکارت 5 میلیون"
