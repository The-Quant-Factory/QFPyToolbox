"""Word clean-up and text repairs: pure functions, no PDF library needed."""

from __future__ import annotations

import time
from collections import Counter

from qfpytoolbox.pdf.geometry import group_lines, join_words, split_phrases
from qfpytoolbox.pdf.text_cleanup import decode_glyph_names, repair_reversed_digits
from qfpytoolbox.pdf.words import BROKEN_GLYPH, Word, clean_text, make_word, repair_broken_word, sign_first, vocabulary


def word(text: str, x0: float, top: float = 100.0, width: float = 20.0, height: float = 10.0) -> Word:
    """Return a word box of the given text and position."""
    return Word(text, x0, top, x0 + width, top + height)


def test_clean_text_folds_and_strips() -> None:
    assert clean_text("  ﬁnance­ـ ") == "finance"
    assert clean_text("a" + BROKEN_GLYPH * 5 + "b") == "ab"


def test_make_word_keeps_raw_only_when_changed() -> None:
    assert make_word("plain", 0, 0, 1, 1).raw == ""
    assert make_word("ﬁn", 0, 0, 1, 1).raw == "ﬁn"


def test_sign_first_moves_a_trailing_minus_but_not_a_year() -> None:
    assert sign_first("2,5-") == "-2,5"
    assert sign_first("2025-") is None
    assert sign_first("abc") is None


def test_broken_glyph_repair_uses_the_document_vocabulary() -> None:
    counts = vocabulary(["الاقتصاد"] * 5 + ["الاستثمار"])
    assert repair_broken_word("الاقت" + BROKEN_GLYPH + "اد", counts) == "الاقتصاد"
    assert repair_broken_word("xy" + BROKEN_GLYPH, Counter()) is None


def test_many_broken_glyphs_never_hang() -> None:
    """143 broken glyphs in one word made the original's regular expression backtrack for 50 minutes."""
    counts = vocabulary(["word" * 10] * 3)
    started = time.monotonic()
    assert repair_broken_word("ab" + BROKEN_GLYPH * 143 + "cd", counts) is None
    assert time.monotonic() - started < 1.0


def test_reversed_digits_are_restored_from_pdfium_text() -> None:
    words = [word("3202ق", 10)]
    fixed = repair_reversed_digits(words, "تقرير 2023ق السنوي")
    assert fixed[0].text == "2023ق"


def test_reversed_digits_left_alone_without_evidence() -> None:
    words = [word("3202ق", 10)]
    assert repair_reversed_digits(words, "تقرير 3202ق السنوي")[0].text == "3202ق"


def test_glyph_names_are_decoded() -> None:
    words, changed = decode_glyph_names([word("u06450631", 10), word("arHamzaAboveCCMP", 40), word("plain", 70)])
    assert changed == 2
    assert [w.text for w in words] == ["مر", "plain"]  # a word that was only a mark name is dropped


def test_lines_phrases_and_reading_order() -> None:
    line = [word("b", 32), word("a", 10), word("far", 200)]
    assert [len(p) for p in split_phrases(line)] == [2, 1]
    assert len(group_lines([word("x", 10, top=100), word("y", 10, top=130)])) == 2
    assert join_words([word("second", 60), word("first", 10)]) == "first second"
    assert join_words([word("أول", 60), word("ثاني", 10)]) == "أول ثاني"
