"""Group headers over their sub-columns on the model path: the header check keeps a group header over every value column
it heads (H1-H4). Synthetic words shaped like the census pages that failed (HCP, Caractéristiques démographiques,
pp. 25 and 70), and the pages that must keep their reading (HCP, Repères 334, p. 2, Arabic; Comptes nationaux, p. 9).
A seam is the shared edge of two touching fills of one colour: ruling_segments gives it as a line, fill_seams says it
is not one a reader sees.
"""

from __future__ import annotations

from qfpytoolbox.pdf.header_check import check_header, fill_seams, lines_and_seams, stacked_tables
from qfpytoolbox.pdf.refill import Cell, refill
from qfpytoolbox.pdf.words import Word


def word(text: str, x0: float, top: float, width: float = 26.0, height: float = 9.0) -> Word:
    """Return a word box."""
    return Word(text, x0, top, x0 + width, top + height)


def numbers(top: float, xs: list[float], values: list[str]) -> list[Word]:
    """Return a row of number words, one at each x."""
    return [word(v, x, top) for x, v in zip(xs, values, strict=True)]


def seam(x: float, top: float, bottom: float) -> tuple[float, float, float, float]:
    """Return the shared edge of two touching fills, as ruling_segments gives it: a vertical line."""
    return (x, top, x, bottom)


def test_h1_a_cell_anchored_on_a_word_in_another_column_does_not_move_the_columns() -> None:
    """Page 25: the model splits the section title "Grands groupes d'âges" and puts "d'âges" alone in column 4; the page
    prints "d'âges" alone once more, as the second line of the column 0 header. That cell anchors on the column 0
    word: column 4 must keep its place, and "Féminin" both its columns."""
    xs = [114, 184, 244, 314]  # Effectifs | % | Effectifs | %: two groups of two value columns
    words = [word("Groupes", 52, 100, 34), word("d'âges", 54, 112, 30),
             word("Masculin", 150, 100, 40), word("Féminin", 278, 100, 36),
             word("Effectifs", 112, 120, 34), word("%", 196, 120, 8), word("Effectifs", 242, 120, 34), word("%", 326, 120, 8)]  # fmt: skip
    grid = [["Groupes d'âges", "Masculin", "Masculin", "Féminin", "Féminin"],
            ["Groupes d'âges", "Effectifs", "%", "Effectifs", "%"]]  # fmt: skip
    for k, label in enumerate(["00-04", "05-09", "10-14", "15-19"]):
        values = [f"1.{k}44.244", f"4,{k}", f"1.{k}44.804", f"3,{k}"]
        words += [word(label, 54, 140 + 20 * k, 30), *numbers(140 + 20 * k, xs, values)]
        grid.append([label, *values])
    words += [word("Grands", 200, 220, 30), word("groupes", 233, 220, 34), word("d'âges", 270, 220, 30)]
    grid.append(["", "", "", "Grands groupes", "d'âges"])
    words += [word("Total", 54, 240, 30), *numbers(240, xs, ["18.195.488", "49,9", "18.295.103", "50,1"])]
    grid.append(["Total", "18.195.488", "49,9", "18.295.103", "50,1"])
    rulings = [seam(235, 96, 134)]  # the border between the Masculin and Féminin fills

    result = check_header(grid, words, (40, 95, 360, 255), rulings)

    assert result.grid[0] == ["Groupes d'âges", "Masculin", "Masculin", "Féminin", "Féminin"]
    assert result.issues == []


def test_h1_refill_column_edges_ignore_a_stray_anchor() -> None:
    """The column edges come from where each column's cells are printed; one cell anchored far away does not stretch
    its column over its neighbours."""
    rows = [("A", "1", "2"), ("B", "3", "4"), ("C", "5", "6"), ("D", "7", "8")]
    cells = [Cell(i, j, 1, 1, text) for i, row in enumerate(rows) for j, text in enumerate(row)]
    cells.append(Cell(4, 2, 1, 1, "Note"))  # printed once, but in column 0
    words = [word(text, 100 + 100 * j, 100 + 20 * i) for i, row in enumerate(rows) for j, text in enumerate(row)]
    words.append(word("Note", 100, 180))

    _, report = refill(cells, words, (90, 90, 400, 200))

    assert 126 < report.x_edges[1] < 200  # between column 0 (100-126) and column 1 (200-226)
    assert 226 < report.x_edges[2] < 300  # between column 1 and column 2 (300-326)


def test_h2_a_line_inside_a_group_header_does_not_leave_a_value_column_without_its_header() -> None:
    """Page 70: "Maroc urbain" is printed from the left of its three columns (M, F, Total); its band is drawn as two
    fills meeting between F and Total. That seam is not a header border: Total keeps "Maroc urbain"."""
    xs = [112, 152, 192, 232, 272, 312]
    words = [word("Groupe", 52, 100, 34), word("Maroc", 112, 100, 28), word("urbain", 142, 100, 30),
             word("Maroc", 262, 100, 28), word("rural", 292, 100, 22)]  # fmt: skip
    words += [word(t, x, 116, 12) for t, x in zip(["M", "F", "Total", "M", "F", "Total"], xs, strict=True)]
    grid = [["Groupe", "Maroc urbain", "Maroc urbain", "Maroc urbain", "Maroc rural", "Maroc rural", "Maroc rural"],
            ["Groupe", "M", "F", "Total", "M", "F", "Total"]]  # fmt: skip
    for k in range(4):
        values = [f"{k},{v}" for v in range(6)]
        words += [word(str(k), 60, 136 + 18 * k, 8), *numbers(136 + 18 * k, xs, values)]
        grid.append([str(k), *values])
    seams = [seam(186, 96, 128), seam(226, 96, 128)]  # inside Maroc urbain; between the two groups

    result = check_header(grid, words, (40, 95, 345, 210), seams, seams)

    assert result.grid[0][1:4] == ["Maroc urbain"] * 3
    assert result.grid[0][4:7] == ["Maroc rural"] * 3


def test_h3_a_line_between_the_value_columns_and_the_label_column_still_splits_the_header() -> None:
    """Repères 334, p. 2 (Arabic, labels on the right): the model stretches the period header over the label column;
    the fill seam between them is the header's border: the label column's header cell stays empty."""
    xs = [112, 152, 192]
    words = [word("Situation", 140, 100, 40), word("Var", 112, 116, 16), word("2026", 152, 116, 20),
             word("2025", 192, 116, 20)]  # fmt: skip
    grid = [["Situation", "Situation", "Situation", "Situation"], ["Var", "2026", "2025", ""]]
    for k, label in enumerate(["Nights", "Arrivals", "Receipts"]):
        values = [f"{k},4", f"3{k} 833", f"3{k} 441"]
        words += [*numbers(136 + 18 * k, xs, values), word(label, 260, 136 + 18 * k, 40)]
        grid.append([*values, label])
    seams = [seam(230, 96, 128)]

    result = check_header(grid, words, (100, 95, 340, 195), seams, seams)

    assert result.grid[0] == ["Situation", "Situation", "Situation", ""]


def test_h4_a_visible_border_still_takes_a_value_column_out_of_a_header() -> None:
    """Comptes nationaux, p. 9: "(En millions de DH)" is printed in a dark box over 2024 and 2025 only, white over
    2023; the model stretches it over 2023 too. The box's edge is a line a reader sees: 2023's cell stays empty."""
    xs = [192, 262, 332]
    words = [word("(En", 270, 100, 16), word("millions", 288, 100, 34), word("de", 324, 100, 10),
             word("DH)", 336, 100, 16), word("Opérations", 60, 116, 44)]  # fmt: skip
    words += [word(t, x, 116, 24) for t, x in zip(["2023", "2024*", "2025**"], xs, strict=True)]
    grid = [["Opérations", "(En millions de DH)", "(En millions de DH)", "(En millions de DH)"],
            ["Opérations", "2023", "2024*", "2025**"]]  # fmt: skip
    for k, label in enumerate(["Valeur ajoutée", "Impôts nets", "PIB"]):
        values = [f"1 3{k}0 158", f"1 4{k}0 407", f"1 5{k}7 747"]
        words += [word(label, 60, 136 + 18 * k, 50), *numbers(136 + 18 * k, xs, values)]
        grid.append([label, *values])
    rulings = [(244, 96, 244, 112)]  # the dark box's left edge: white on its left

    result = check_header(grid, words, (40, 95, 370, 195), rulings)

    assert result.grid[0] == ["Opérations", "", "(En millions de DH)", "(En millions de DH)"]


def fill(
    x0: float, x1: float, colour: tuple | float, top: float = 90.0, bottom: float = 110.0, stroke: bool = False
) -> dict:
    """Return a filled rectangle as pdfplumber gives it."""
    return {"x0": x0, "x1": x1, "top": top, "bottom": bottom, "width": x1 - x0, "height": bottom - top,
            "stroke": stroke, "fill": True, "non_stroking_color": colour}  # fmt: skip


def test_h5_only_touching_fills_of_one_colour_make_a_seam() -> None:
    """Page 70's band: two dark fills meeting at x 260.8 make a seam; a fill beside another colour, a stroked
    rectangle, a gap between fills or a line drawn along the edge do not."""
    dark, green = (0.91, 0.58, 0.38, 0.28), (0.44, 0.0, 0.98, 0.0)
    assert fill_seams([fill(175.7, 260.8, dark), fill(260.8, 303.3, dark)]) == [(260.8, 90.0, 260.8, 110.0)]
    assert fill_seams([fill(175.7, 260.8, dark), fill(260.8, 303.3, green)]) == []
    assert fill_seams([fill(175.7, 260.8, 0.9), fill(260.8, 303.3, 0.9)]) == [(260.8, 90.0, 260.8, 110.0)]  # greys
    assert fill_seams([fill(175.7, 260.8, 0.9), fill(260.8, 303.3, 0.5)]) == []
    assert fill_seams([fill(175.7, 260.8, dark, stroke=True), fill(260.8, 303.3, dark)]) == []
    assert fill_seams([fill(175.7, 258.0, dark), fill(260.8, 303.3, dark)]) == []
    line = {"x0": 260.8, "x1": 260.8, "top": 90.0, "bottom": 110.0}
    assert fill_seams([fill(175.7, 260.8, dark), fill(260.8, 303.3, dark)], [line]) == []
    stacked = [fill(36, 87, 0.9, top=380, bottom=395.8), fill(36, 87, 0.9, top=395.8, bottom=411.3)]
    assert fill_seams(stacked) == [(36, 395.8, 87, 395.8)]  # one above the other: a horizontal seam
    assert fill_seams([stacked[0], fill(36, 87, 0.5, top=395.8, bottom=411.3)]) == []


def stroke(y: float, width: float, colour: float = 0.5, x0: float = 23.0, x1: float = 403.0) -> dict:
    """Return a horizontal stroked line as pdfplumber gives it: its points, not its width."""
    return {"x0": x0, "x1": x1, "top": y, "bottom": y, "linewidth": width, "stroking_color": colour}


def test_h6_a_thick_stroke_is_a_band_its_edges_are_the_lines() -> None:
    """Maroc en chiffres p. 90: grey bands drawn as 11-point strokes came out as lines through the middle of their
    text ("In thousands of tonnes"); a reader sees the band's edges."""
    lines, seams = lines_and_seams([stroke(145.2, 11.0), stroke(166.8, 0.15, (0, 0, 0))], [])

    assert (23.0, 139.7, 403.0, 139.7) in lines and (23.0, 150.7, 403.0, 150.7) in lines
    assert (23.0, 145.2, 403.0, 145.2) not in lines
    assert (23.0, 166.8, 403.0, 166.8) in lines  # a thin line stays as it is
    assert seams == []


def test_h6_two_touching_bands_of_one_colour_leave_a_seam() -> None:
    """Two grey strokes stacked edge to edge read as one band: no line shows where they meet."""
    _, seams = lines_and_seams([stroke(100.0, 10.0), stroke(110.0, 10.0)], [])

    assert seams == [(23.0, 105.0, 403.0, 105.0)]


PLUM = (0.0, 1.0, 0.15, 0.6)
REPERES_BOX = (28.4, 647.1, 287.6, 800.6)


def reperes_p2_words() -> list[Word]:
    """Repères p. 2, the stock market and funds tables: header words on the plum bands, then rows of values."""
    out = [word("2025", 200, 662), word("2026", 130, 662), word("%", 40, 662, 10)]
    out += [w for top in (690, 704, 719) for w in numbers(top, [40, 120, 200], ["4,0", "1 284,08", "1 548,13"])]
    out += [word("2026", 200, 748), word("2026", 130, 748), word("%", 40, 748, 10)]
    out += [w for top in (765, 779) for w in numbers(top, [40, 120, 200], ["0,0", "627", "627"])]
    return out


def test_h7_a_second_band_in_the_header_colour_starts_a_new_table() -> None:
    """Repères p. 2: the model gave one table for the stock market and, under it, the funds, whose header sits on a
    second plum band like the first table's. The table splits where that band starts."""
    fills = [fill(29, 158, PLUM, 648.7, 660.9), fill(158, 286, PLUM, 648.7, 660.9), fill(105, 158, PLUM, 660.9, 671.4),
             fill(158, 286, PLUM, 660.9, 671.4), fill(105, 158, PLUM, 733.9, 758.7), fill(158, 286, PLUM, 733.9, 758.7)]  # fmt: skip
    assert stacked_tables(REPERES_BOX, reperes_p2_words(), fills) == [
        (28.4, 647.1, 287.6, 733.9),
        (28.4, 733.9, 287.6, 800.6),
    ]


def test_h7_zebra_rows_in_the_header_colour_do_not_split_a_table() -> None:
    """Rows shaded one in two, in the header's colour: one row of values between bands, no new table."""
    fills = [fill(29, 286, PLUM, 648.7, 671.4)] + [fill(29, 286, PLUM, top - 1, top + 11) for top in (704, 748, 779)]
    assert stacked_tables(REPERES_BOX, reperes_p2_words(), fills) == [REPERES_BOX]


def test_h7_a_band_of_another_colour_does_not_split_a_table() -> None:
    fills = [fill(29, 286, PLUM, 648.7, 671.4), fill(29, 286, 0.9, 746.9, 758.7)]
    assert stacked_tables(REPERES_BOX, reperes_p2_words(), fills) == [REPERES_BOX]


def test_h7_a_table_whose_first_band_is_not_at_its_top_does_not_split() -> None:
    """A shaded total row and another lower down are no header bands: the table has no header band on top."""
    fills = [fill(29, 286, PLUM, 703, 715), fill(29, 286, PLUM, 764, 776)]
    assert stacked_tables(REPERES_BOX, reperes_p2_words(), fills) == [REPERES_BOX]
