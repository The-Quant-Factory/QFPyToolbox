"""MYK-S6-22 (L1-L13): a ruled table's cells, merged cells included, read from the page's drawn lines.

A ruled table needs no model: its lines give the cells exactly. ``read_lattice`` returns None whenever the lines do
not give a whole table, and the structure model is then used, as before. Synthetic lines and words; the last test
reads the questionnaire's page 5 (no model).
"""

from __future__ import annotations

import pytest

from qfpytoolbox.pdf.grid import Merge
from qfpytoolbox.pdf.lattice import read_lattice
from qfpytoolbox.pdf.words import Word

THIN = 0.5


def word(text: str, x0: float, top: float, width: float = 24.0, height: float = 10.0) -> Word:
    """Return a word box."""
    return Word(text, x0, top, x0 + width, top + height)


def ruled(xs: list[float], ys: list[float], missing: set = frozenset()) -> list[tuple[float, float, float, float]]:
    """Return the ruling segments of a grid with column edges ``xs`` and row edges ``ys``, one per elementary border.

    ``missing`` holds the borders not drawn: ``("h", i, j)`` is the horizontal border at ``ys[i]`` over column ``j``,
    ``("v", i, j)`` the vertical border at ``xs[j]`` beside row ``i``.
    """
    out = []
    for i, y in enumerate(ys):
        for j in range(len(xs) - 1):
            if ("h", i, j) not in missing:
                out.append((xs[j], y - THIN / 2, xs[j + 1], y + THIN / 2))
    for j, x in enumerate(xs):
        for i in range(len(ys) - 1):
            if ("v", i, j) not in missing:
                out.append((x - THIN / 2, ys[i], x + THIN / 2, ys[i + 1]))
    return out


def in_cell(text: str, xs: list[float], ys: list[float], i: int, j: int) -> Word:
    """Return a word centred in elementary cell ``(i, j)``."""
    middle_x, middle_y = (xs[j] + xs[j + 1]) / 2, (ys[i] + ys[i + 1]) / 2
    return word(text, middle_x - 12, middle_y - 5)


def test_l1_a_drawn_grid_gives_its_cells() -> None:
    xs, ys = [10, 110, 210, 310], [10, 30, 50, 70]
    words = [in_cell(f"r{i}c{j}", xs, ys, i, j) for i in range(3) for j in range(3)]
    lattice = read_lattice((5, 5, 315, 75), ruled(xs, ys), words)
    assert lattice is not None
    assert lattice.grid == [[f"r{i}c{j}" for j in range(3)] for i in range(3)]
    assert lattice.merged == []


def test_l2_n38_block_a_label_merged_down_six_rows() -> None:
    """N38's block: columns long tick | short tick | item | label; the label column has no inner line over 6 rows."""
    xs = [10, 70, 130, 330, 450]
    ys = [10 + 20 * k for k in range(7)]
    missing = {("h", i, 3) for i in range(1, 6)}
    items = ["paved road", "road passable by car", "primary school", "college", "lycee", "health centre"]
    words = []
    for i, item in enumerate(items):
        words += [in_cell("X", xs, ys, i, 0), in_cell("X", xs, ys, i, 1)]
        words += [word(part, 140 + 45 * k, ys[i] + 5, width=40) for k, part in enumerate(item.split())]
    label = ["distance", "in km", "to the", "nearest", "facilities"]
    words += [word(part, 360, 22 + 20 * k, width=60) for k, part in enumerate(label)]
    lattice = read_lattice((5, 5, 455, 135), ruled(xs, ys, missing), words)
    assert lattice is not None
    assert lattice.merged == [Merge(row=0, col=3, row_span=6, col_span=1)]
    assert [row[2] for row in lattice.grid] == items
    assert all(row[0] == "X" and row[1] == "X" for row in lattice.grid)
    assert all(row[3] == "distance in km to the nearest facilities" for row in lattice.grid)


def test_l3_a_header_merged_over_three_columns() -> None:
    xs, ys = [10, 110, 210, 310], [10, 30, 50]
    missing = {("v", 0, 1), ("v", 0, 2)}
    words = [word("Population", 120, 15, width=70)] + [in_cell(str(j), xs, ys, 1, j) for j in range(3)]
    lattice = read_lattice((5, 5, 315, 55), ruled(xs, ys, missing), words)
    assert lattice is not None
    assert lattice.merged == [Merge(row=0, col=0, row_span=1, col_span=3)]
    assert lattice.grid == [["Population"] * 3, ["0", "1", "2"]]


def test_l4_an_open_frame_is_refused() -> None:
    xs, ys = [10, 110, 210], [10, 30, 50]
    missing = {("v", i, 2) for i in range(2)}  # the right side of the frame is not drawn
    words = [in_cell("a", xs, ys, i, j) for i in range(2) for j in range(2)]
    assert read_lattice((5, 5, 215, 55), ruled(xs, ys, missing), words) is None


def test_l5_a_word_outside_every_cell_is_refused() -> None:
    xs, ys = [10, 110, 210], [10, 30, 50]
    words = [in_cell("a", xs, ys, i, j) for i in range(2) for j in range(2)] + [word("note", 215, 25, width=20)]
    assert read_lattice((5, 5, 240, 55), ruled(xs, ys), words) is None


def test_l6_an_l_shaped_region_is_refused() -> None:
    xs, ys = [10, 110, 210, 310], [10, 30, 50, 70]
    missing = {("v", 0, 1), ("h", 1, 0)}  # cells (0,0), (0,1) and (1,0) form an L
    words = [in_cell("a", xs, ys, i, j) for i in range(3) for j in range(3)]
    assert read_lattice((5, 5, 315, 75), ruled(xs, ys, missing), words) is None


def test_l7_arabic_words_of_a_cell_read_right_to_left() -> None:
    xs, ys = [10, 210, 310], [10, 30, 50]
    words = [word("التجهيزات", 120, 15, width=60), word("أقرب", 70, 15, width=40)]
    words += [in_cell("X", xs, ys, 0, 1), in_cell("طريق", xs, ys, 1, 0), in_cell("X", xs, ys, 1, 1)]
    lattice = read_lattice((5, 5, 315, 55), ruled(xs, ys), words)
    assert lattice is not None
    assert lattice.grid[0][0] == "التجهيزات أقرب"


def test_l8_lines_drawn_twice_close_together_are_one_line() -> None:
    xs, ys = [10, 110, 210], [10, 30, 50]
    rulings = ruled(xs, ys) + [(10, 31.2, 210, 31.7)]  # the middle rule drawn again 1.2 points lower
    words = [in_cell("a", xs, ys, i, j) for i in range(2) for j in range(2)]
    lattice = read_lattice((5, 5, 215, 55), rulings, words)
    assert lattice is not None
    assert len(lattice.grid) == 2


def test_l9_a_frame_with_row_rules_and_no_column_rules_is_refused() -> None:
    """Three printed columns with no line between them: one cell would hold three values on one line."""
    xs, ys = [10, 310], [10, 30, 50, 70]
    words = [word(text, 20 + 100 * j, 15 + 20 * i) for i in range(3) for j, text in enumerate(("Item", "12.5", "9.8"))]
    assert read_lattice((5, 5, 315, 75), ruled(xs, ys), words) is None


def test_l10_a_shaded_header_with_three_names_and_no_lines_between_is_refused() -> None:
    """A header drawn as one filled block (its edges are rulings) over three columns ruled only below it."""
    xs, ys = [10, 110, 210, 310], [10, 30, 50, 70]
    missing = {("v", 0, 1), ("v", 0, 2)}
    words = [word(name, 30 + 100 * j, 15) for j, name in enumerate(("Region", "2023", "2024"))]
    words += [in_cell(str(i * 3 + j), xs, ys, i, j) for i in (1, 2) for j in range(3)]
    assert read_lattice((5, 5, 315, 75), ruled(xs, ys, missing), words) is None


def test_l11_body_rows_with_no_lines_between_them_are_refused() -> None:
    """Mega-BAM (bam09 p1): columns ruled, body rows not; each column's 22 values would fall in one tall cell."""
    xs, ys = [10, 110, 210, 310], [10, 30, 190]
    words = [in_cell(name, xs, ys, 0, j) for j, name in enumerate(("City", "Count", "Amount"))]
    words += [
        word(text, 20 + 100 * j, 35 + 18 * k) for k in range(8) for j, text in enumerate((f"C{k}", f"{k}1", f"{k}2"))
    ]
    assert read_lattice((5, 5, 315, 195), ruled(xs, ys), words) is None


def test_l12_two_numbers_split_by_a_border_the_pdf_does_not_draw_stay_two_cells() -> None:
    """Mega-BAM (bam01 p22): one piece of column line is missing in the PDF between "3,0" and "3,0"; each number lies
    wholly inside its own column, so the cells are not merged. A number centred over two columns stays merged."""
    xs, ys = [10, 110, 210, 310], [10, 30, 50, 70]
    words = [
        in_cell(f"r{i}c{j}", xs, ys, i, j)
        for i in range(3)
        for j in range(3)
        if (i, j) not in {(1, 1), (1, 2), (2, 1), (2, 2)}
    ]
    words += [in_cell("3,0", xs, ys, 1, 1), in_cell("3,0", xs, ys, 1, 2), word("100", 198, 55)]
    lattice = read_lattice((5, 5, 315, 75), ruled(xs, ys, {("v", 1, 2), ("v", 2, 2)}), words)
    assert lattice is not None
    assert lattice.grid[1] == ["r1c0", "3,0", "3,0"]
    assert lattice.grid[2] == ["r2c0", "100", "100"] and lattice.merged == [Merge(2, 1, 1, 2)]


def test_l13_boxes_drawn_inside_the_cells_are_refused() -> None:
    """Mega-BAM (bam01 p24): each cell holds a smaller box, centred; the boxes' edges split the label's cell and the
    values' cells at different heights, and the values would be copied into two rows. Refused: the model reads it."""
    xs, ys = [10, 200, 260, 320], [10, 30, 52]
    rulings = ruled(xs, ys)
    for left, right in zip(xs, xs[1:], strict=False):  # inner boxes: inset 3.5 points
        tops = (30, 41, 52) if left == 10 else (35.6, 46.4)
        rulings += [(left + 3.5, y - 0.25, right - 3.5, y + 0.25) for y in tops]
        rulings += [(x - 0.25, tops[0], x + 0.25, tops[-1]) for x in (left + 3.5, right - 3.5)]
    words = [word(t, x, 15, height=8) for t, x in (("Item", 20), ("2020", 215), ("2019", 275))]
    words += [word("Filling", 20, 32, height=8), word("rate", 50, 32, height=8), word("30 April", 20, 42, height=8)]
    words += [word("49,0", 215, 37, height=8), word("59,4", 275, 37, height=8)]
    assert read_lattice((5, 5, 325, 57), rulings, words) is None


QUESTIONNAIRE = "hcp__questions_recensement_2024_AR.pdf"
P5_TABLE = (56.0, 56.2, 547.3, 726.8)  # the layout model's box of page 5's table, as found at 24d1d21


@pytest.mark.pdf_corpus
def test_l2_questionnaire_page_5_is_read_from_its_lines(corpus) -> None:
    """N38's page: every cell is drawn. No model: the text layer's words and the page's lines only."""
    from qfpytoolbox.pdf.header_check import ruling_segments
    from qfpytoolbox.pdf.text_layer import read_text_layer

    path = corpus(QUESTIONNAIRE)
    words = read_text_layer(path, [5]).words[5]
    lattice = read_lattice(P5_TABLE, ruling_segments(path, 5), words)
    assert lattice is not None
    width = len(lattice.grid[0])
    block = [m for m in lattice.merged if m.row_span == 6 and m.col_span == 1 and m.col == width - 1]
    assert len(block) == 1, "the facilities label: one cell over 6 rows in the label column"
    rows = range(block[0].row, block[0].row + 6)
    assert all(lattice.grid[i][0] == "X" and lattice.grid[i][1] == "X" for i in rows)
    above = lattice.grid[block[0].row - 1]  # renewable energy: ticked in the long questionnaire only
    assert above[0] == "X" and above[1] == ""
