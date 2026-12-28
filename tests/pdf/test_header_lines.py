"""A structure-model row holding two printed rows: a title over its columns, and the line under it (Y1-Y6).

Repères (HCP), p. 2, 8 tables of one shape: a header band of two lines, the period title ("Situation from January
to September") over the year columns and, under it, the years and "Var %". The model gave most tables one row for
both lines: each column mixed its title words with its year, or a spanning box over the title line took the years'
positions and the years were lost. What says two rows: one phrase runs across column borders on its own line while
another line of the row has words in separate columns. A header cell wrapped over two lines stays in its column.
Latin words stand in for the Arabic ones; the rule does not read the script.
"""

from __future__ import annotations

from qfpytoolbox.pdf.grid import Merge, place_words
from qfpytoolbox.pdf.header_check import header_rows
from qfpytoolbox.pdf.labels import regroup_labels
from qfpytoolbox.pdf.words import Word


def word(text: str, x0: float, top: float, width: float = 30.0, height: float = 10.0) -> Word:
    """Return a word box."""
    return Word(text, x0, top, x0 + width, top + height)


COLUMNS = [(50, 80, 150, 200), (150, 80, 200, 200), (200, 80, 250, 200), (250, 80, 300, 200)]
TITLE = "Situation from January to September"


def title(top: float = 92) -> list[Word]:
    """Return the period title, one phrase over columns 1-3 (gaps of 3 points)."""
    return [word("Situation", 155, top, 40), word("from", 198, top, 20), word("January", 221, top, 35),
            word("to", 259, top, 10), word("September", 272, top, 26)]  # fmt: skip


def years(top: float = 106) -> list[Word]:
    """Return the line under the title: the unit over the labels, the years, "Var %"."""
    return [word("(MDH)", 60, top), word("2025", 165, top, 20), word("2026", 215, top, 20), word("Var", 255, top, 18),
            word("%", 276, top, 8)]  # fmt: skip


def values(label: str, top: float, numbers: tuple[str, str, str]) -> list[Word]:
    """Return a body line."""
    return [word(label, 60, top, 40)] + [word(n, 160 + 50 * k, top, 25) for k, n in enumerate(numbers)]


def test_y1_a_box_over_the_title_line_does_not_take_the_years() -> None:
    """Trade table: the model's row holds both lines; its spanning box covers the title line and half the year line."""
    rows = [(50, 90, 300, 116), (50, 120, 300, 136)]
    span = (158, 90, 300, 110.5)  # the years' centres (111) lie under it
    words = [*title(), *years(), *values("Exports", 122, ("532,4", "597,6", "12,2"))]
    placement = place_words(rows, COLUMNS, [span], words)

    assert placement.grid == [["", TITLE, TITLE, TITLE], ["(MDH)", "2025", "2026", "Var %"],
                              ["Exports", "532,4", "597,6", "12,2"]]  # fmt: skip
    assert Merge(0, 1, 1, 3) in placement.merged
    assert placement.unplaced == [] and placement.doubled == []


def test_y2_with_no_box_the_title_is_still_one_cell_over_its_columns() -> None:
    """Fishing, energy, money tables: one row for both lines and no spanning box; each column mixed title and year."""
    rows = [(50, 90, 300, 118), (50, 120, 300, 136)]
    words = [*title(), *years(), *values("Exports", 122, ("532,4", "597,6", "12,2"))]
    placement = place_words(rows, COLUMNS, [], words)

    assert placement.grid[:2] == [["", TITLE, TITLE, TITLE], ["(MDH)", "2025", "2026", "Var %"]]
    assert Merge(0, 1, 1, 3) in placement.merged


def test_y3_every_printed_row_inside_the_model_row_comes_out() -> None:
    """Public finance table: one model row over the title, the years and the first two body rows."""
    rows = [(50, 90, 300, 142), (50, 142, 300, 156)]
    words = [*title(), *years(), *values("Revenue", 119, ("325,2", "371,4", "14,2")),
             *values("Spending", 131, ("265,8", "290,7", "9,3")), *values("Debt", 144, ("35,1", "37,1", "5,9"))]  # fmt: skip
    placement = place_words(rows, COLUMNS, [], words)

    assert placement.grid == [["", TITLE, TITLE, TITLE], ["(MDH)", "2025", "2026", "Var %"],
                              ["Revenue", "325,2", "371,4", "14,2"], ["Spending", "265,8", "290,7", "9,3"],
                              ["Debt", "35,1", "37,1", "5,9"]]  # fmt: skip


def test_y4_header_cells_wrapped_over_two_lines_stay_one_row() -> None:
    """Comptes nationaux p. 33: every header cell wraps over two lines inside its column; no phrase crosses one."""
    rows = [(50, 90, 300, 116), (50, 120, 300, 136)]
    words = [word("Code", 60, 99, 25), word("Non", 155, 92, 18), word("fin.", 155, 104, 18), word("Fin.", 205, 92, 18),
             word("corp.", 205, 104, 22), word("Total", 255, 92, 25), word("S1", 255, 104, 12),
             *values("F89", 122, ("1,3", "15,3", "5,6"))]  # fmt: skip
    placement = place_words(rows, COLUMNS, [], words)

    assert placement.grid[0] == ["Code", "Non fin.", "Fin. corp.", "Total S1"]


def test_y5_a_label_wrapped_over_values_stays_one_row() -> None:
    """A body label over two lines, its values on the second: one printed row."""
    rows = [(50, 90, 300, 116)]
    words = [word("Production", 60, 92, 40), word("non", 102, 92, 15), *values("market", 104, ("24,4", "25,1", "2,9"))]
    placement = place_words(rows, COLUMNS, [], words)

    assert placement.grid == [["Production non market", "24,4", "25,1", "2,9"]]


def test_y6_a_unit_across_two_columns_over_a_lone_label_stays_one_row() -> None:
    """Fishing table, row 3: "(thousand tons)" runs across a column border, the other line has one label only."""
    rows = [(50, 90, 300, 116)]
    words = [word("(thousand", 120, 92, 40), word("tons)", 163, 92, 25), word("Catch", 60, 104, 30)]
    placement = place_words(rows, COLUMNS, [], words)

    assert len(placement.grid) == 1


def test_y7_a_provisional_year_marked_before_it_is_a_header() -> None:
    """Repères p. 2 prints the provisional year as "*2026"; the line of years is a header row, not values."""
    grid = [["", TITLE, TITLE, TITLE], ["(MDH)", "2025", "*2026", "Var %"], ["Exports", "532,4", "597,6", "12,2"]]
    assert header_rows(grid) == 2


# Repères p. 2, public finance, as place_words reads it once the header is two rows (word boxes rounded).
PUBLIC_FINANCE_WORDS = [
    ("الوضعية", 117, 106, 145, 121), ("من", 107, 106, 116, 121), ("يناير", 89, 106, 104, 121), ("إلى", 77, 106, 88, 121),
    ("شتنبر", 57, 106, 74, 121), ("(بمليون", 268, 120, 284, 132), ("درهم)", 254, 120, 265, 132), ("م", 127, 120, 130, 129),
    ("التغير", 40, 120, 57, 132), ("*2026", 78, 122, 101, 132), ("%", 32, 123, 39, 130), ("2025", 130, 124, 148, 132),
    ("المداخيل", 258, 130, 287, 140), ("العادية", 235, 130, 257, 140), ("201", 135, 132, 148, 140), ("325", 120, 132, 132, 140),
    ("448", 89, 132, 102, 140), ("371", 74, 132, 87, 140), ("14,2", 40, 132, 55, 140), ("النفقات", 266, 138, 288, 150),
    ("العادية", 241, 138, 263, 150), ("841", 135, 141, 148, 149), ("265", 120, 141, 132, 149), ("683", 89, 141, 102, 149),
    ("290", 74, 141, 87, 149), ("9,3", 44, 141, 55, 149), ("الدين", 274, 146, 289, 162), ("العمومي", 249, 147, 273, 162),
    ("074", 135, 151, 148, 159), ("35", 124, 151, 132, 159), ("139", 89, 151, 102, 159), ("37", 79, 151, 87, 159),
    ("5,9", 44, 151, 55, 159), ("الاستثمار", 257, 159, 288, 171), ("024", 135, 162, 148, 170), ("73", 124, 162, 132, 170),
    ("813", 89, 162, 102, 170), ("82", 79, 162, 87, 170), ("13,4", 40, 162, 55, 170), ("الرصيد", 265, 168, 288, 181),
    ("الصافي", 244, 168, 262, 181), ("للحسابات", 212, 168, 243, 181), ("الخصوصية", 249, 178, 288, 190), ("840", 135, 181, 148, 189),
    ("-39", 121, 181, 132, 189), ("278", 89, 181, 102, 189), ("-32", 75, 181, 87, 189), ("رصيد", 269, 188, 288, 201),
    ("الميزانية", 239, 188, 269, 201), ("العامة", 218, 188, 239, 201), ("505", 135, 192, 148, 200), ("-53", 121, 192, 132, 200),
    ("326", 89, 192, 102, 200), ("-34", 75, 192, 87, 200),
]  # fmt: skip
PUBLIC_FINANCE_GRID = [
    ["", "الوضعية من يناير إلى شتنبر", "الوضعية من يناير إلى شتنبر", ""],
    ["التغير %", "*2026", "2025 م", "(بمليون درهم)"],
    ["14,2", "371 448", "325 201", "المداخيل العادية"],
    ["9,3", "290 683", "265 841", "النفقات العادية"],
    ["5,9", "37 139", "35 074", "الدين العمومي"],
    ["13,4", "82 813", "73 024", "الاستثمار"],
    ["", "-32 278", "-39 840", "الرصيد الصافي للحسابات الخصوصية"],
    ["", "-34 326", "-53 505", "رصيد الميزانية العامة"],
]


def test_y8_rewriting_wrapped_labels_never_drops_a_word_the_structure_placed() -> None:
    """Two label lines the geometry cannot decide keep the structure's labels on the rows either side; the first line
    of the next label, given to such a row, was then written nowhere and that label came out half."""
    words = [Word(text, x0, top, x1, bottom) for text, x0, top, x1, bottom in PUBLIC_FINANCE_WORDS]
    out, _ = regroup_labels(PUBLIC_FINANCE_GRID, words, (28, 105, 288, 204))

    assert [row[3] for row in out[5:]] == ["الاستثمار", "الرصيد الصافي للحسابات الخصوصية", "رصيد الميزانية العامة"]


SIX = [(50, 80, 150, 200), (150, 80, 200, 200), (200, 80, 250, 200), (250, 80, 300, 200), (300, 80, 350, 200),
       (350, 80, 400, 200)]  # fmt: skip


def test_y9_cells_centred_on_different_lines_are_one_row() -> None:
    """Census p. 18: one header row whose cells are centred, one on one line, another on two; across the row the
    lines interleave, but under each title only its own continuation follows."""
    rows = [(50, 90, 400, 118)]
    words = [word("Growth", 255, 94, 30), word("rate", 288, 94, 30), word("Population", 160, 100, 40),
             word("in", 203, 100, 8), word("2024", 214, 100, 20), word("Region", 60, 106, 30),
             word("annual", 255, 106, 28), word("mean", 286, 106, 22), word("2014-24", 311, 106, 30),
             word("Weight", 355, 106, 30)]  # fmt: skip
    placement = place_words(rows, SIX, [], words)

    assert len(placement.grid) == 1


def test_y10_a_title_wrapped_over_two_lines_stays_one_cell_over_the_line_under_it() -> None:
    """A title over two lines, then the years under it, all in one model row: the cut goes above the years only."""
    rows = [(50, 90, 300, 130), (50, 132, 300, 146)]
    words = [*title(92), word("(provisional)", 180, 104, 60), *years(118), *values("Exports", 134, ("1", "2", "3"))]
    placement = place_words(rows, COLUMNS, [], words)

    wrapped = f"{TITLE} (provisional)"
    assert placement.grid[:2] == [["", wrapped, wrapped, wrapped], ["(MDH)", "2025", "2026", "Var %"]]
