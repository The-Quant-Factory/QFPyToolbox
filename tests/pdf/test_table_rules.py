"""Grids, refill, header check, row labels, table confidence and document assembly, on synthetic words."""

from __future__ import annotations

from qfpytoolbox.pdf.assembly import Element, assemble, find_units
from qfpytoolbox.pdf.grid import grid_from_boxes, stacked_cuts
from qfpytoolbox.pdf.header_check import check_header, header_rows
from qfpytoolbox.pdf.labels import regroup_labels
from qfpytoolbox.pdf.refill import Cell, refill
from qfpytoolbox.pdf.tables import _confidence, is_table_of_contents, placed_share
from qfpytoolbox.pdf.words import Word


def word(text: str, x0: float, top: float, width: float = 30.0, height: float = 10.0) -> Word:
    """Return a word box."""
    return Word(text, x0, top, x0 + width, top + height)


def table_words() -> list[Word]:
    """Return a 3-row table: a header (Item, 2023, 2024) and two value rows."""
    rows = [("Item", "2023", "2024"), ("Exports", "12.5", "13.1"), ("Imports", "9.8", "10.2")]
    return [word(text, 100 + 100 * j, 100 + 20 * i) for i, row in enumerate(rows) for j, text in enumerate(row)]


def test_grid_from_boxes_places_words_by_centre() -> None:
    rows = [(90, 95, 400, 115), (90, 115, 400, 135), (90, 135, 400, 155)]
    columns = [(95, 90, 190, 160), (195, 90, 290, 160), (295, 90, 390, 160)]
    grid = grid_from_boxes(rows, columns, [], table_words())
    assert grid == [["Item", "2023", "2024"], ["Exports", "12.5", "13.1"], ["Imports", "9.8", "10.2"]]


def test_two_printed_rows_in_one_value_cell_are_cut() -> None:
    cell = [word("8.1", 300, 100), word("1.5", 300, 200)]
    assert len(stacked_cuts([cell])) == 1


def test_refill_puts_each_word_in_its_cell() -> None:
    cells = [Cell(i, j, 1, 1, text) for i, row in enumerate([("Item", "2023", "2024"), ("Exports", "12.5", "13.1"),
             ("Imports", "9.8", "10.2")]) for j, text in enumerate(row)]  # fmt: skip
    grid, report = refill(cells, table_words(), (90, 90, 400, 160))
    assert grid[2] == ["Imports", "9.8", "10.2"]
    assert report.unplaced_words == 0


def test_header_check_merges_a_repeated_column() -> None:
    grid = [["Item", "2023", "2023"], ["Exports", "12.5", "12.5"], ["Imports", "9.8", "9.8"]]
    result = check_header(grid, table_words(), (90, 90, 400, 160))
    assert len(result.grid[0]) == 2
    assert result.fixed == 1


def test_header_rows_count_years_as_header() -> None:
    assert header_rows([["", "2023", "2024"], ["Exports", "12.5", "13.1"]]) == 1


def test_row_labels_leave_a_clean_table_unchanged() -> None:
    grid = [["Item", "2023", "2024"], ["Exports", "12.5", "13.1"], ["Imports", "9.8", "10.2"]]
    out, report = regroup_labels(grid, table_words(), (90, 90, 400, 160))
    assert out == grid
    assert report.changed_rows == 0


def test_placed_share_counts_numbers_in_cells() -> None:
    grid = [["Exports", "12.5"], ["Imports", "in the last 12 months"]]
    assert placed_share(grid, ["Exports", "12.5", "12", "9.8"]) == 0.667
    assert placed_share(grid, ["text only"]) is None


def test_table_of_contents_is_recognised() -> None:
    grid = [["Introduction", "3"], ["Growth outlook", "7"], ["Public finances", "12"], ["Annex", "20"]]
    assert is_table_of_contents(grid, page_count=24)
    assert not is_table_of_contents(grid, page_count=10)


def test_multi_level_header_is_medium_without_a_second_model() -> None:
    grid = [["", "Actual", "Actual"], ["", "2023", "2024"], ["Exports", "12.5", "13.1"]]
    level, reasons = _confidence(grid, 1.0, None, None, from_ocr=False)
    assert level == "medium"
    assert "multi-level header not checked by a second model" in reasons


def test_unreadable_numbers_make_a_table_low() -> None:
    grid = [["", "2024"], ["Exports", "[unreadable]"]]
    level, _ = _confidence(grid, 1.0, None, None, from_ocr=True)
    assert level == "low"


def test_find_units() -> None:
    assert find_units("Tableau 1 (en millions de dirhams)") == "en millions de dirhams"
    assert find_units("Exports, in percent of GDP") == "in percent of GDP"
    assert find_units("Plain title") is None


def test_a_table_over_a_page_break_becomes_one_element() -> None:
    header = ["Item", "2023", "2024"]
    first = Element("table", "table", 1, (50, 600, 500, 780), grid=[header, ["A", "1", "2"]], header_rows=1,
                    confidence="high", title="Table 1")  # fmt: skip
    second = Element("table", "table", 2, (50, 60, 500, 200), grid=[header, ["B", "3", "4"]], header_rows=1,
                     confidence="medium")  # fmt: skip
    elements = assemble([(1, 595.0, [first]), (2, 595.0, [second])])
    assert len(elements) == 1
    assert elements[0].grid == [header, ["A", "1", "2"], ["B", "3", "4"]]
    assert (elements[0].page, elements[0].last_page, elements[0].confidence) == (1, 2, "medium")


def test_reading_order_reads_the_left_column_first() -> None:
    right = Element("text", "text", 1, (320, 100, 550, 140), text="right")
    left = Element("text", "text", 1, (40, 120, 280, 160), text="left")
    footer = Element("text", "page_footer", 1, (40, 800, 550, 820), text="footer")
    ordered = assemble([(1, 595.0, [footer, right, left])])
    assert [e.text for e in ordered] == ["left", "right", "footer"]
