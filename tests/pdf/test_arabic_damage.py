"""Arabic damage of a text layer, the decision to re-read a page, and the merge of the two readings: pure functions."""

from __future__ import annotations

import pytest

from qfpytoolbox.pdf.arabic_damage import (
    DAMAGE_LIMIT,
    MIN_ARABIC_WORDS,
    ArabicDamage,
    arabic_damage,
    is_damaged_arabic_word,
    merge_reread,
    needs_reread,
)
from qfpytoolbox.pdf.words import Word


def word(text: str, x0: float, top: float = 100.0, width: float = 30.0, height: float = 10.0) -> Word:
    """Return a word box of the given text and position."""
    return Word(text, x0, top, x0 + width, top + height)


@pytest.mark.parametrize(
    "token",
    ["في", "التي", "الأخيرة", "أيضاً", "مكتبةً", "جزءاً", "و", "أ)", "ب.", "2024ق", "(السكان)", "تحديد،"],
)
def test_whole_words_are_not_damaged(token: str) -> None:
    assert not is_damaged_arabic_word(token)


@pytest.mark.parametrize(
    "token",
    [
        "ي",  # a two-letter shape split: ي ف for في
        "ة",
        "تحدٌد",  # yeh read as a tanwin inside the word
        "السكانً",  # yeh read as a tanwin at the end of a word that takes none
        "المانونٌٌن",
        "أهداؾ",  # feh read as a letter Arabic does not use
        "کتاب",  # a Persian kaf
        "الأنتernet",  # a letter of another alphabet inside the word
    ],
)
def test_broken_words_are_damaged(token: str) -> None:
    assert is_damaged_arabic_word(token)


def test_damage_counts_arabic_tokens_only() -> None:
    damage = arabic_damage(["Taux 12,5 %", "الأسر في", "ي ف", "تحدٌد"])
    assert damage == ArabicDamage(words=5, damaged=3)
    assert damage.share == pytest.approx(0.6)
    assert arabic_damage(["Population totale", "2024"]) == ArabicDamage()
    assert ArabicDamage().share == 0.0


def test_damage_adds_up_over_pages() -> None:
    assert ArabicDamage(10, 1) + ArabicDamage(30, 3) == ArabicDamage(40, 4)


def test_a_page_with_enough_words_decides_by_itself() -> None:
    damaged_file = ArabicDamage(1000, 200)
    clean_file = ArabicDamage(1000, 0)
    assert needs_reread(ArabicDamage(MIN_ARABIC_WORDS, 1), clean_file) is (1 / MIN_ARABIC_WORDS >= DAMAGE_LIMIT)
    assert needs_reread(ArabicDamage(100, 10), clean_file)
    assert not needs_reread(ArabicDamage(100, 2), damaged_file)


def test_a_short_page_follows_the_whole_file() -> None:
    assert needs_reread(ArabicDamage(5, 0), ArabicDamage(1000, 200))
    assert not needs_reread(ArabicDamage(5, 3), ArabicDamage(1000, 10))
    assert not needs_reread(ArabicDamage(5, 3), ArabicDamage(MIN_ARABIC_WORDS - 1, 10))
    assert not needs_reread(ArabicDamage(), ArabicDamage(1000, 200))


def test_merge_takes_ocr_arabic_and_keeps_layer_numbers_and_latin() -> None:
    layer = [
        word("تحدٌد", 300),
        word("ي", 260, width=8),
        word("ف", 250, width=8),
        word("45,9", 200),
        word("Taux", 100),
        word("2024ق", 400),
    ]
    ocr = [
        word("تحديد", 301),
        word("في", 250, width=18),
        word("45,6", 200),  # a misread number: the layer's stays
        word("[unreadable]", 100),
        word("ق", 420, width=10),  # covers the layer's word holding a digit: dropped
        word("قيمة", 300, top=700),  # covers no layer word (text inside a logo): dropped
    ]
    merged = merge_reread(layer, ocr)
    assert sorted(w.text for w in merged) == sorted(["تحديد", "في", "45,9", "Taux", "2024ق"])
    assert {w.text for w in merged if w.reread == "ocr"} == {"تحديد", "في"}


def test_merge_keeps_layer_arabic_ocr_missed() -> None:
    layer = [word("تحدٌد", 300), word("السكان", 200)]
    merged = merge_reread(layer, [word("تحديد", 300)])
    assert [w.text for w in merged] == ["السكان", "تحديد"]


def test_merge_replaces_letters_drawn_without_width() -> None:
    """A broken font may draw a split letter with no advance: its box is a line inside the word OCR reads."""
    layer = [word("القصي", 300), Word("ر", 296.0, 100.0, 296.0, 110.0), word("ة", 285, width=8)]
    merged = merge_reread(layer, [word("القصيرة", 285, width=45)])
    assert [w.text for w in merged] == ["القصيرة"]
