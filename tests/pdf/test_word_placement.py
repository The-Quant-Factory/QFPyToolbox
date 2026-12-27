"""MYK-S6-22 (W1-W4): every word of a table is placed in exactly one cell, or the table says so.

The structure model's boxes can leave a word between two rows (lost) or put it in two merged cells (used twice).
``place_words`` reports both; the confidence then drops to low with the words named, and assembly puts a low table in
review. The numbers check alone missed this on text tables (N38's page 5: "X" only).
"""

from __future__ import annotations

from qfpytoolbox.pdf.grid import grid_from_boxes, place_words
from qfpytoolbox.pdf.tables import _confidence
from qfpytoolbox.pdf.words import Word


def word(text: str, x0: float, top: float, width: float = 30.0, height: float = 10.0) -> Word:
    """Return a word box."""
    return Word(text, x0, top, x0 + width, top + height)


COLUMNS = [(95, 0, 190, 200), (195, 0, 290, 200), (295, 0, 390, 200)]


def table_words() -> list[Word]:
    """Return a 3-row table: a header (Item, 2023, 2024) and two value rows."""
    rows = [("Item", "2023", "2024"), ("Exports", "12.5", "13.1"), ("Imports", "9.8", "10.2")]
    return [word(text, 100 + 100 * j, 100 + 20 * i) for i, row in enumerate(rows) for j, text in enumerate(row)]


ROWS = [(90, 95, 400, 115), (90, 115, 400, 135), (90, 135, 400, 155)]


def test_w1_a_word_between_two_row_boxes_is_reported() -> None:
    """N38: "road passable by car" sat in a 3-point gap between two row boxes and vanished."""
    rows = [(90, 95, 400, 113), (90, 117, 400, 135), (90, 135, 400, 155)]
    lost = word("passable", 100, 110)  # centre at 115: in the gap
    placement = place_words(rows, COLUMNS, [], [*table_words(), lost])
    assert placement.unplaced == [lost]
    level, reasons = _confidence(placement.grid, None, None, None, False, unplaced=["طريق", "سالك", "للسيارات"])
    assert level == "low"
    assert "3 words in no cell: طريق سالك للسيارات" in reasons


def test_w2_two_merged_boxes_over_one_position_keep_the_larger_and_report_the_word() -> None:
    first = (95, 95, 290, 135)  # columns 0-1 over rows 0-1
    second = (195, 120, 390, 155)  # columns 1-2 over rows 1-2: overlaps the first at row 1, column 1
    shared = word("shared", 220, 122)  # centre (235, 127): inside both boxes
    words = [word("left", 100, 100), shared, word("right", 320, 140)]
    placement = place_words(ROWS, COLUMNS, [first, second], words)
    assert placement.doubled == [shared]
    assert placement.grid[1][1] == placement.grid[0][0], "row 1, column 1 keeps the box covering it most"
    level, reasons = _confidence(placement.grid, None, None, None, False, doubled=["shared"])
    assert level == "low"
    assert "1 word in two cells: shared" in reasons


def test_w3_a_clean_grid_is_unchanged() -> None:
    placement = place_words(ROWS, COLUMNS, [], table_words())
    assert placement.unplaced == [] and placement.doubled == []
    assert placement.grid == grid_from_boxes(ROWS, COLUMNS, [], table_words())
    assert _confidence(placement.grid, 1.0, None, None, False) == _confidence(placement.grid, 1.0, None, None, False,
                                                                             unplaced=[], doubled=[])  # fmt: skip


def test_w4_a_lost_label_lowers_a_table_whose_numbers_are_all_placed() -> None:
    """The numbers check gives 100 %; the lost label still makes the table low."""
    grid = [["Item", "2023", "2024"], ["", "12.5", "13.1"], ["Imports", "9.8", "10.2"]]
    assert _confidence(grid, 1.0, None, None, False)[0] == "high"
    level, reasons = _confidence(grid, 1.0, None, None, False, unplaced=["Exports"])
    assert level == "low"
    assert "1 word in no cell: Exports" in reasons


def test_c1_damaged_arabic_words_are_listed_once_per_merged_cell() -> None:
    """Page 2 after the re-read: "م ّ عین ة" still damaged; a merged cell's words are counted once, not per position."""
    from qfpytoolbox.pdf.grid import Merge
    from qfpytoolbox.pdf.tables import _damage

    grid = [["لأنشطة م عین", "لأنشطة م عین"], ["X", "X"]]
    assert _damage(grid, [Merge(0, 0, 1, 2)]) == ["2 damaged Arabic words: م عین"]
    assert _damage([["الجنسية", "X"]], []) == []
    assert _damage([["Tableau Avril T1 clés", "23 781"]], []) == [], "French words and numbers are not Arabic damage"
