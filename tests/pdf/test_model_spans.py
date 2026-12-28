"""The structure model's spanning cells drawn twice (G1-G3): one printed cell, one merged cell.

Census report (HCP, Caractéristiques démographiques), p. 70: the model gives "Maroc rural" two near-identical boxes
over its three columns, and "RGPH-2024" one box over nine columns plus one over the last six. Each grid position went
to the box covering it most, so the duplicates shared the positions out: one kept a single position, which is no
merged cell, and that column lost its header; the word inside both boxes counted as placed twice.
"""

from __future__ import annotations

from qfpytoolbox.pdf.grid import Merge, place_words
from qfpytoolbox.pdf.words import Word


def word(text: str, x0: float, top: float, width: float = 30.0, height: float = 10.0) -> Word:
    """Return a word box."""
    return Word(text, x0, top, x0 + width, top + height)


COLUMNS = [(50, 80, 100, 160), (100, 80, 150, 160), (150, 80, 200, 160), (200, 80, 250, 160), (250, 80, 300, 160)]
ROWS = [(50, 90, 300, 110), (50, 110, 300, 130), (50, 130, 300, 150)]


def body() -> list[Word]:
    """Return the sub-header row and one value row under columns 1-4."""
    out = [word(t, 110 + 50 * j, 113, 20) for j, t in enumerate(["M", "F", "M", "F"])]
    return out + [word(v, 110 + 50 * j, 133, 20) for j, v in enumerate(["4,0", "3,5", "0,7", "1,2"])]


def test_g1_two_boxes_over_the_same_cells_are_one_merged_cell() -> None:
    """Maroc rural: two boxes over columns 1-3, a few points apart; each covers some positions best."""
    first, second = (100, 90, 246, 110), (104, 90, 250, 110)  # the first fits column 1, the second column 3
    rural = word("Rural", 160, 93)
    placement = place_words(ROWS, COLUMNS, [first, second], [rural, *body()])

    assert placement.grid[0][1:4] == ["Rural", "Rural", "Rural"]
    assert Merge(0, 1, 1, 3) in placement.merged
    assert placement.doubled == []


def test_g2_a_box_inside_a_larger_one_with_the_same_words_is_the_larger() -> None:
    """RGPH-2024: one box over columns 1-4 and one over columns 3-4 only, both holding the word; the smaller one
    fits its cells better, so it took them and left the larger one a single position."""
    larger, smaller = (103, 91, 297, 109), (200, 90, 300, 110)
    census = word("RGPH-2024", 210, 93, 40)
    placement = place_words(ROWS, COLUMNS, [larger, smaller], [census, *body()])

    assert placement.grid[0][1:5] == ["RGPH-2024"] * 4
    assert Merge(0, 1, 1, 4) in placement.merged
    assert placement.doubled == []


def test_g3_group_boxes_inside_a_wide_box_holding_both_groups_stay_two_cells() -> None:
    """A wide box over two group headers holds both groups' words: it is not the same cell as either group."""
    wide, urban_box, rural_box = (102, 91, 298, 109), (100, 90, 200, 110), (200, 90, 300, 110)
    words = [word("Urban", 135, 93), word("Rural", 235, 93), *body()]
    placement = place_words(ROWS, COLUMNS, [wide, urban_box, rural_box], words)

    assert placement.grid[0][1:5] == ["Urban", "Urban", "Rural", "Rural"]
    assert placement.doubled == []


CODE_ROWS = [(30, 380, 300, 396), (30, 396, 300, 411), (30, 411, 300, 427)]
CODE_COLUMNS = [(36, 370, 87, 430), (87, 370, 200, 430), (200, 370, 300, 430)]


def code_rows() -> list[Word]:
    """Return Comptes nationaux p. 13's rows: a coded row, a section label with no code, a coded row."""
    return [word("D.63", 45, 384, 24), word("Transferts", 95, 384, 50), word("125 340", 230, 384, 40),
            word("Emplois", 95, 399, 40),
            word("D.63", 45, 415, 24), word("Transferts", 95, 415, 50), word("125 340", 230, 415, 40)]  # fmt: skip


def test_g4_a_drawn_line_through_a_box_over_two_rows_splits_it() -> None:
    """Comptes nationaux, p. 13: the model drew "D.63" twice over its row and the "Emplois" row below; the page draws
    a line between the two rows. The code stays in its own row."""
    boxes = [(42, 379, 81, 408), (42, 379, 80, 409)]
    line = (36.0, 395.8, 87.0, 395.8)
    placement = place_words(CODE_ROWS, CODE_COLUMNS, boxes, code_rows(), rulings=[line])

    assert [row[0] for row in placement.grid] == ["D.63", "", "D.63"]
    assert placement.merged == []


def test_g4_the_same_box_with_only_a_fill_seam_between_the_rows_stays_merged() -> None:
    """Two fills of one colour meeting between the rows draw no line: the model's box is kept."""
    boxes = [(42, 379, 81, 408)]
    seam = (36.0, 395.8, 87.0, 395.8)
    placement = place_words(CODE_ROWS, CODE_COLUMNS, boxes, code_rows(), rulings=[seam], seams=[seam])

    assert [row[0] for row in placement.grid] == ["D.63", "D.63", "D.63"]
    assert Merge(0, 0, 2, 1) in placement.merged


def test_g4_a_line_drawn_in_pieces_still_splits_a_box() -> None:
    """Comptes nationaux, p. 19: the band's top edge comes as one line per filled cell (Code, Opérations); together
    they cross the model's box over both cells and both rows."""
    rows = [(36, 93, 340, 106), (36, 107, 340, 122), (36, 122, 340, 137)]
    columns = [(42, 90, 83, 140), (83, 90, 340, 140)]
    words = [word("Code", 50, 110, 25), word("Opérations", 180, 110, 50), word("P.1", 50, 125, 15),
             word("Production", 95, 125, 50)]  # fmt: skip
    boxes = [(42, 94, 337, 119)]
    pieces = [(36.0, 106.6, 87.0, 106.6), (87.0, 106.6, 342.0, 106.6)]
    placement = place_words(rows, columns, boxes, words, rulings=pieces)

    assert placement.grid[:2] == [["", ""], ["Code", "Opérations"]]


HEADER_COLUMNS = [(20, 80, 140, 200), (140, 80, 196, 200), (196, 80, 250, 200), (250, 80, 310, 200)]


def header_words() -> list[Word]:
    """Return a two-line header band over 89-118 (Census p. 15 shape) and one body row at 121."""
    first = [word("Region", 24, 92), word("Sum", 160, 92, 20), word("Rur.", 215, 92, 20), word("Urb.", 270, 92, 20)]
    second = [word("Province", 24, 105, 40), word("Total", 160, 105, 25), word("Rural", 215, 105, 25),
              word("Urban", 270, 105, 25)]  # fmt: skip
    body = [
        word("Tanger", 24, 121),
        word("4 066", 160, 121, 25),
        word("1 380", 215, 121, 25),
        word("2 686", 270, 121, 25),
    ]
    return first + second + body


def test_g5_a_word_between_two_rows_goes_to_the_cell_box_holding_it() -> None:
    """Census p. 15: the row box holds the header's first line only; the model's cell boxes cover both lines down to
    the next row. The second line was in no cell: 11 words lost, no column named."""
    rows = [(20, 89, 310, 99), (20, 118, 310, 132)]
    cells = [(22, 89, 140, 118), (140, 89, 196, 118), (197, 90, 247, 119), (250, 89, 310, 118)]
    placement = place_words(rows, HEADER_COLUMNS, cells, header_words())

    assert placement.grid == [["Region Province", "Sum Total", "Rur. Rural", "Urb. Urban"],
                              ["Tanger", "4 066", "1 380", "2 686"]]  # fmt: skip
    assert placement.unplaced == []


def test_g5_a_cell_box_reaching_into_the_next_row_still_claims_its_word() -> None:
    """A cell box reaching 3 points into the next row's box covers one position: its word between the rows is its."""
    rows = [(20, 89, 310, 99), (20, 112, 310, 132)]
    words = [word("Region", 24, 92), word("Total", 160, 102, 25), word("Tanger", 24, 118), word("4 066", 160, 118, 25)]
    placement = place_words(rows, HEADER_COLUMNS, [(140, 89, 196, 115)], words)

    assert [row[:2] for row in placement.grid] == [["Region", "Total"], ["Tanger", "4 066"]]


def test_g5_a_box_in_one_column_claims_no_word_of_another_column() -> None:
    """Census p. 70: a label box in column 0 over two rows; "RGPH-2014", between two rows in another column, is no
    word of it and stays in no cell."""
    rows = [(20, 89, 310, 99), (20, 118, 310, 132)]
    words = [word("Region", 24, 92), word("RGPH", 215, 104, 25), word("Tanger", 24, 121), word("4 066", 160, 121, 25)]
    placement = place_words(rows, HEADER_COLUMNS, [(22, 89, 140, 118)], words)

    assert [w.text for w in placement.unplaced] == ["RGPH"]


def test_g6_a_line_inside_two_overlapping_row_boxes_is_one_row() -> None:
    """Census p. 15: the model gave Taourirt two row boxes, 297-308 and 306-317; its line (centre 307) lay in both and
    the row came out twice."""
    rows = [(20, 286, 310, 297), (20, 297, 308.5, 308), (20, 306, 310, 317), (20, 317, 310, 328)]
    lines = [("Oujda", "576", "54", "522"), ("Taourirt", "220", "73", "146"), ("Fes", "4 479", "1 598", "2 881")]
    tops = [287, 302, 319]
    words = [word(t, x, top, 25) for (label, *values), top in zip(lines, tops, strict=True)
             for t, x in zip([label, *values], [24, 160, 215, 270], strict=True)]  # fmt: skip
    placement = place_words(rows, HEADER_COLUMNS, [], words)

    assert placement.grid == [list(line) for line in lines]
    assert placement.doubled == []


def test_g6_a_value_inside_two_overlapping_column_boxes_is_written_once() -> None:
    """Census p. 12: two column boxes over the "Total" column; "146" came out in both."""
    columns = [(20, 80, 140, 200), (140, 80, 196, 200), (150, 80, 200, 200), (200, 80, 250, 200)]
    rows = [(20, 118, 250, 132)]
    words = [word("Tanger", 24, 121), word("146", 162, 121, 20), word("129", 215, 121, 20)]
    placement = place_words(rows, columns, [], words)

    assert placement.grid[0].count("146") == 1
    assert placement.doubled == []


P12_COLUMNS = [(20, 80, 140, 160), (140, 80, 196, 160), (196, 80, 250, 160), (250, 80, 306, 160)]
P12_ROWS = [(20, 80, 306, 99), (20, 99, 306, 120), (20, 120, 306, 135)]


def p12_words() -> list[Word]:
    """Census p. 12: a two-line group header over Total, Rural and Urban, their sub-headers, one value row."""
    group = [word("Communes", 200, 82, 50, 8)]  # the first line, centred over the three columns
    second = [word("Number", 176, 94, 25, 7), word("of", 203, 94, 7, 7), word("communes", 212, 94, 35, 7)]
    subs = [word(t, 155 + 54 * j, 106, 25, 8) for j, t in enumerate(["Total", "Rural", "Urban"])]
    values = [word(v, 160 + 54 * j, 123, 15, 8) for j, v in enumerate(["146", "129", "17"])]
    return [*group, *second, *subs, word("Tanger", 24, 123, 40, 8), *values]


def test_g7_a_box_over_two_separately_printed_cells_is_no_merged_cell() -> None:
    """Census p. 12: a box over "Total" and "Rural" (and the lower half of "Number of") wrote both into both
    columns; each sub-header is printed apart, in its own column."""
    group = (140, 80, 306, 92)  # the first line only: the second line's centres (97.5) lie under it
    both = (150, 96, 230, 119)  # over Total and Rural, and the centres of "Number" and "of"
    placement = place_words(P12_ROWS, P12_COLUMNS, [group, both], p12_words())

    assert placement.grid[1] == ["", "Total", "Rural", "Urban"]
    assert placement.grid[2] == ["Tanger", "146", "129", "17"]


def test_g7_a_merged_cell_keeps_its_cells_words_and_the_rest_of_their_phrase() -> None:
    """Census p. 12: the group header's box held its first line; "Number of" lay in the cells it took, outside the
    box, and was lost; "communes", the same phrase, stayed alone in the third column."""
    group = (140, 80, 306, 92)
    placement = place_words(P12_ROWS, P12_COLUMNS, [group], p12_words())

    assert placement.grid[0] == ["", *["Communes Number of communes"] * 3]
    assert Merge(0, 1, 1, 3) in placement.merged
    assert placement.unplaced == []
    assert placement.doubled == []


def test_g7_a_year_over_two_sub_headers_on_one_model_row_keeps_its_box() -> None:
    """Census p. 78: "2025", raised over Area and Number, shares one model row with the Arabic sub-headers printed
    apart under it; the box holds a line of its own (the year), so it is a merged cell and both columns keep 2025."""
    columns = [(22, 340, 123.5, 450), (123.6, 340, 180.9, 450), (181.4, 340, 219, 450)]
    rows = [(22, 342.2, 219, 358.5), (22, 358.7, 219, 376.8), (22, 377.2, 219, 394)]
    words = [Word("2025", 177.6, 343.8, 194.9, 351.9), Word("المساحة", 147.6, 348.1, 176.1, 360.7),
             Word("العدد", 196.0, 348.1, 213.1, 360.7), Word("Region", 24.1, 355.3, 48.7, 363.5),
             Word("Area", 160.8, 365.4, 175.7, 373.5), Word("Number", 187.3, 365.4, 212.7, 373.5),
             Word("Tanger", 24, 380, 60, 388), Word("4 951.96", 140, 380, 175, 388), Word("16 912", 190, 380, 215, 388)]  # fmt: skip
    year = (123.4, 342.0, 218.4, 358.3)
    placement = place_words(rows, columns, [year], words)

    assert all("2025" in cell for cell in placement.grid[0][1:])
    assert placement.grid[1][1:] == ["Area", "Number"]
