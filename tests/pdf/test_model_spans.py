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
