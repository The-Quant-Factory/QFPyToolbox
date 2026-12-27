"""MYK-S6-22 (S1-S5, H1-H3): merged cells and section headers kept in the output.

``table_cells`` gets ``row_span, col_span, anchor_row, anchor_col, section``. A merged cell's text is written once, at
its top-left position (its anchor); each position it covers holds no text, spans 0, and its anchor. ``filled_grid``
gives back the grid readers used before (every position with its cell's text), and an extraction written before
these columns existed reads as plain cells. A row is a header row wherever it is: the top header, or a section
header repeated inside the table.
"""

from __future__ import annotations

import pandas as pd

from qfpytoolbox.dataset import read_dataset, write_dataset
from qfpytoolbox.pdf.assembly import Element, assemble
from qfpytoolbox.pdf.document import ExtractedDocument, build_document, filled_grid, table_frame
from qfpytoolbox.pdf.grid import Merge
from qfpytoolbox.pdf.header_check import find_sections

LABEL = "distance to the nearest facilities"
GRID = [
    ["Item", "Short", "Long"],
    [LABEL, "X", "X"],
    [LABEL, "X", "X"],
    ["Waste disposal", "X", "X"],
]
MERGED = [Merge(row=1, col=0, row_span=2, col_span=1)]


def table(grid=GRID, merged=MERGED, header_rows: int = 1, element_id: str = "p1-t1") -> Element:
    """Return an assembled table element."""
    element = Element("table", "table", 1, (50, 100, 500, 300), grid=grid, header_rows=header_rows,
                      confidence="high", merged=list(merged))  # fmt: skip
    element.element_id, element.last_page = element_id, 1
    return element


def document(*elements: Element) -> ExtractedDocument:
    """Return the extraction of the given elements."""
    return build_document("t.pdf", "0" * 64, "fr", {}, [], list(elements), 1)


def cell(doc: ExtractedDocument, row: int, col: int) -> dict:
    """Return one position's row of ``table_cells``."""
    cells = doc.table_cells
    return cells[(cells["row"] == row) & (cells["col"] == col)].iloc[0].to_dict()


def test_s1_a_merged_cell_is_written_once_at_its_anchor() -> None:
    doc = document(table())
    anchor, covered, plain = cell(doc, 1, 0), cell(doc, 2, 0), cell(doc, 1, 1)
    assert (anchor["text"], anchor["row_span"], anchor["col_span"]) == (LABEL, 2, 1)
    assert (anchor["anchor_row"], anchor["anchor_col"]) == (1, 0)
    assert (covered["text"], covered["row_span"], covered["col_span"]) == ("", 0, 0)
    assert (covered["anchor_row"], covered["anchor_col"]) == (1, 0)
    assert (plain["text"], plain["row_span"], plain["col_span"], plain["anchor_row"], plain["anchor_col"]) == (
        "X", 1, 1, 1, 1)  # fmt: skip
    assert (doc.table_cells["text"] == LABEL).sum() == 1


def test_s2_filled_grid_gives_back_the_grid_as_before() -> None:
    assert filled_grid(document(table()), "p1-t1") == GRID


def test_s3_table_frame_names_columns_as_before() -> None:
    grid = [["Region", "2023-2024", "2023-2024"], ["", "Q1", "Q2"], ["Rabat", "1.5", "2.5"]]
    merged = [Merge(row=0, col=1, row_span=1, col_span=2), Merge(row=0, col=0, row_span=2, col_span=1)]
    grid[1][0] = "Region"
    plain = table_frame(document(table(grid, [], header_rows=2)), "p1-t1")
    spanned = table_frame(document(table(grid, merged, header_rows=2)), "p1-t1")
    assert list(spanned.columns) == list(plain.columns) == ["Region", "2023-2024 / Q1", "2023-2024 / Q2"]
    assert spanned.values.tolist() == plain.values.tolist()


def test_s4_an_extraction_written_before_spans_reads_as_plain_cells(tmp_path) -> None:
    doc = document(table(merged=[]))
    old = ["element_id", "row", "col", "text", "is_header"]
    doc.table_cells = pd.DataFrame(doc.table_cells[old].to_dict("records"), columns=old)
    write_dataset(str(tmp_path / "old"), doc)
    loaded = read_dataset(ExtractedDocument, str(tmp_path / "old"))
    cells = loaded.table_cells
    assert (cells["row_span"] == 1).all() and (cells["col_span"] == 1).all()
    assert (cells["anchor_row"] == cells["row"]).all() and (cells["anchor_col"] == cells["col"]).all()
    assert (cells["section"] == 0).all()
    assert filled_grid(loaded, "p1-t1") == GRID


def test_s5_merged_cells_survive_dropped_columns_and_a_page_break() -> None:
    header = ["Item", "", "Short", "Long"]
    first = Element("table", "table", 1, (50, 600, 500, 780), header_rows=1, confidence="high",
                    grid=[header, [LABEL, "", "X", "X"], [LABEL, "", "X", "X"]],
                    merged=[Merge(row=1, col=0, row_span=2, col_span=1)])  # fmt: skip
    second = Element("table", "table", 2, (50, 60, 500, 200), header_rows=1, confidence="high",
                     grid=[header, ["Ticks", "", "Title", "Title"]],
                     merged=[Merge(row=1, col=2, row_span=1, col_span=2)])  # fmt: skip
    joined = assemble([(1, 595.0, [first]), (2, 595.0, [second])])
    assert len(joined) == 1
    assert joined[0].grid[3] == ["Ticks", "Title", "Title"]
    assert joined[0].merged == [
        Merge(row=1, col=0, row_span=2, col_span=1),
        Merge(row=3, col=1, row_span=1, col_span=2),
    ]


# Page 5 of the questionnaire, in the extraction's column order (long tick, short tick, label).
FORM = "استمارة الأسرة والمسكن"
SECTIONED = [
    [FORM, FORM, "ظروف السكن"],
    ["المطولة", "القصيرة", "ظروف السكن"],
    ["X", "X", "نوع المسكن"],
    ["X", "", "استعمال الطاقات المتجددة"],
    [FORM, FORM, "خلاصة البحث"],
    ["المطولة", "القصيرة", "خلاصة البحث"],
    ["X", "X", "نتيجة الاستجواب"],
]
SECTION_MERGES = [
    Merge(row=0, col=0, row_span=1, col_span=2), Merge(row=0, col=2, row_span=2, col_span=1),
    Merge(row=4, col=0, row_span=1, col_span=2), Merge(row=4, col=2, row_span=2, col_span=1),
]  # fmt: skip


def test_h1_section_headers_repeated_inside_a_table_are_headers() -> None:
    is_header, section = find_sections(SECTIONED, SECTION_MERGES, header_rows=2)
    assert is_header == [True, True, False, False, True, True, False]
    assert section == [0, 0, 0, 0, 4, 4, 4]


def test_h1_the_output_marks_them() -> None:
    doc = document(table(SECTIONED, SECTION_MERGES, header_rows=2))
    rows = doc.table_cells.drop_duplicates("row").sort_values("row")
    assert rows["is_header"].tolist() == [True, True, False, False, True, True, False]
    assert rows["section"].tolist() == [0, 0, 0, 0, 4, 4, 4]


def test_h2_a_row_merged_across_the_table_with_no_value_is_a_section_title() -> None:
    grid = [["Item", "2023", "2024"], ["Exports", "12.5", "13.1"], ["Services", "Services", "Services"],
            ["Tourism", "4.1", "4.4"]]  # fmt: skip
    is_header, section = find_sections(grid, [Merge(row=2, col=0, row_span=1, col_span=3)], header_rows=1)
    assert is_header == [True, False, True, False]
    assert section == [0, 0, 2, 2]


def test_h3_rows_with_ticks_or_numbers_are_never_headers() -> None:
    grid = [["Item", "2023", "2024"], ["Item", "12.5", "13.1"], ["X", "X", "X"]]
    is_header, section = find_sections(grid, [], header_rows=1)
    assert is_header == [True, False, False]
    assert section == [0, 0, 0]
