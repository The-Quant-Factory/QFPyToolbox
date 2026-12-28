"""The result of an extraction: :class:`ExtractedDocument`, an :class:`~qfpytoolbox.dataset.iDataSet` saved with
:func:`~qfpytoolbox.dataset.write_dataset` (three Arrow tables and a JSON file).

- ``pages``: one row a page: ``page, kind, width_pt, height_pt, angle, script, words_from, arabic_damage,
  review_reasons``. ``arabic_damage`` is the share of the page's Arabic words that cannot be whole words (see
  :mod:`~qfpytoolbox.pdf.arabic_damage`), empty for a page without Arabic.
- ``elements``: one row an element, in reading order: ``element_id, page, last_page, element_type, label, x0, top,
  x1, bottom, text, title, units, units_from, confidence, confidence_reasons, words_from, in_review``.
  A table continued over a page break is one element from ``page`` to ``last_page``.
- ``table_cells``: one row a grid position: ``element_id, row, col, text, is_header, row_span, col_span, anchor_row,
  anchor_col, section`` (MYK-S6-22). A merged cell's text is written once, at its top-left position (its anchor),
  with the rows and columns it spans; each other position it covers holds no text, spans 0, and its anchor. A plain
  cell spans 1 and 1 and is its own anchor. ``is_header`` marks header rows wherever they are (a form repeats its
  column names before each section); ``section`` is the row where the header block above a row starts.
  :func:`filled_grid` gives each position its cell's text. An extraction written before these columns reads as
  plain cells in one section.

Boxes are PDF points with a top-left origin. Reasons are joined with ``"; "``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from qfpytoolbox.dataset import iDataSet
from qfpytoolbox.pdf.assembly import Element
from qfpytoolbox.pdf.header_check import find_sections
from qfpytoolbox.pdf.pages import PageResult

__all__ = [
    "CELL_COLUMNS",
    "ELEMENT_COLUMNS",
    "PAGE_COLUMNS",
    "ExtractedDocument",
    "build_document",
    "filled_grid",
    "table_frame",
    "to_markdown",
]

PAGE_COLUMNS = [
    "page", "kind", "width_pt", "height_pt", "angle", "script", "words_from", "arabic_damage", "review_reasons",
]  # fmt: skip
ELEMENT_COLUMNS = [
    "element_id", "page", "last_page", "element_type", "label", "x0", "top", "x1", "bottom", "text", "title",
    "units", "units_from", "confidence", "confidence_reasons", "words_from", "in_review",
]  # fmt: skip
CELL_COLUMNS = [
    "element_id", "row", "col", "text", "is_header", "row_span", "col_span", "anchor_row", "anchor_col", "section",
]  # fmt: skip


def _empty(columns: list[str]) -> pd.DataFrame:
    """Return an empty frame with the given columns."""
    return pd.DataFrame({column: [] for column in columns})


@dataclass
class ExtractedDocument(iDataSet):
    """One PDF's text, tables, charts and pictures, element by element, with where each came from."""

    file_name: str = ""
    sha256: str = ""
    page_count: int = 0
    language: str = ""
    pipeline: dict = field(default_factory=dict)
    pages: pd.DataFrame = field(default_factory=lambda: _empty(PAGE_COLUMNS))
    elements: pd.DataFrame = field(default_factory=lambda: _empty(ELEMENT_COLUMNS))
    table_cells: pd.DataFrame = field(default_factory=lambda: _empty(CELL_COLUMNS))

    def __post_init__(self) -> None:
        """Read an extraction written before merged cells were kept (MYK-S6-22) as plain cells in one section."""
        cells = self.table_cells
        if "row" in cells.columns and "row_span" not in cells.columns:
            cells = cells.copy()
            cells["row_span"], cells["col_span"] = 1, 1
            cells["anchor_row"], cells["anchor_col"], cells["section"] = cells["row"], cells["col"], 0
            self.table_cells = cells

    @property
    def review(self) -> list[str]:
        """The ids of the elements to look at before trusting them."""
        return self.elements.loc[self.elements["in_review"].astype(bool), "element_id"].tolist()


def _page_row(page: PageResult) -> dict:
    """Return a page's row of the ``pages`` table."""
    return {"page": page.page, "kind": page.kind, "width_pt": page.width_pt, "height_pt": page.height_pt,
            "angle": page.angle, "script": page.script, "words_from": page.words_from,
            "arabic_damage": page.arabic_damage, "review_reasons": "; ".join(page.review_reasons)}  # fmt: skip


def _element_row(element: Element) -> dict:
    """Return an element's row of the ``elements`` table."""
    x0, top, x1, bottom = element.box if element.box else (None, None, None, None)
    return {"element_id": element.element_id, "page": element.page, "last_page": element.last_page,
            "element_type": element.element_type, "label": element.label, "x0": x0, "top": top, "x1": x1,
            "bottom": bottom, "text": element.text, "title": element.title, "units": element.units,
            "units_from": element.units_from, "confidence": element.confidence,
            "confidence_reasons": "; ".join(element.reasons), "words_from": element.words_from,
            "in_review": element.in_review}  # fmt: skip


def build_document(name: str, sha256: str, language: str, pipeline: dict, pages: list[PageResult],
                   elements: list[Element], page_count: int) -> ExtractedDocument:  # fmt: skip
    """Return the dataset of an extraction from its pages and assembled elements."""
    cells = [cell for e in elements if e.element_type in ("table", "table_of_contents") for cell in _cells(e)]
    return ExtractedDocument(
        file_name=name,
        sha256=sha256,
        page_count=page_count,
        language=language,
        pipeline=pipeline,
        pages=pd.DataFrame([_page_row(p) for p in pages], columns=PAGE_COLUMNS),
        elements=pd.DataFrame([_element_row(e) for e in elements], columns=ELEMENT_COLUMNS),
        table_cells=pd.DataFrame(cells, columns=CELL_COLUMNS),
    )


def filled_grid(document: ExtractedDocument, element_id: str) -> list[list[str]]:
    """Return one table's grid with each merged cell's text in every position it covers (MYK-S6-22): the grid readers
    had before merged cells were kept."""
    cells = document.table_cells[document.table_cells["element_id"] == element_id]
    if cells.empty:
        raise KeyError(f"no table {element_id!r} in {document.file_name!r}")
    text = {(int(c["row"]), int(c["col"])): str(c["text"] if c["text"] is not None else "")
            for c in cells.to_dict("records")}  # fmt: skip
    anchors = {(int(c["row"]), int(c["col"])): (int(c["anchor_row"]), int(c["anchor_col"]))
               for c in cells.to_dict("records")}  # fmt: skip
    rows, cols = max(r for r, _ in text) + 1, max(c for _, c in text) + 1
    return [[text.get(anchors.get((i, j), (i, j)), "") for j in range(cols)] for i in range(rows)]


def _cells(element: Element) -> list[dict]:
    """Return a table's ``table_cells`` rows: a merged cell's text once at its anchor, its sections (MYK-S6-22)."""
    is_header, section = find_sections(element.grid, element.merged, element.header_rows)
    anchors, spans = {}, {}
    for merge in element.merged:
        spans[(merge.row, merge.col)] = (merge.row_span, merge.col_span)
        for i in range(merge.row, merge.row + merge.row_span):
            for j in range(merge.col, merge.col + merge.col_span):
                anchors[(i, j)] = (merge.row, merge.col)
    out = []
    for i, row in enumerate(element.grid):
        for j, text in enumerate(row):
            anchor = anchors.get((i, j), (i, j))
            row_span, col_span = spans.get((i, j), (1, 1)) if anchor == (i, j) else (0, 0)
            out.append({"element_id": element.element_id, "row": i, "col": j,
                        "text": text if anchor == (i, j) else "", "is_header": is_header[i], "row_span": row_span,
                        "col_span": col_span, "anchor_row": anchor[0], "anchor_col": anchor[1],
                        "section": section[i]})  # fmt: skip
    return out


def table_frame(document: ExtractedDocument, element_id: str) -> pd.DataFrame:
    """Return one table as a DataFrame: its top header rows joined into column names, its body rows as rows (header
    rows further down, a section's column names again, are left out)."""
    grid = filled_grid(document, element_id)
    cells = document.table_cells[document.table_cells["element_id"] == element_id]
    flagged = set(cells.loc[cells["is_header"].astype(bool), "row"].astype(int))
    top = []
    for i in range(len(grid)):
        if i not in flagged:
            break
        top.append(i)
    width = len(grid[0]) if grid else 0
    names = [" / ".join(dict.fromkeys(grid[r][c] for r in top if grid[r][c].strip())) or f"column_{c}"
             for c in range(width)]  # fmt: skip
    body = pd.DataFrame([row for i, row in enumerate(grid) if i not in flagged], columns=range(width))
    body.columns = _unique(names)
    return body


def _unique(names: list[str]) -> list[str]:
    """Return column names made unique with a numeric suffix."""
    seen: dict[str, int] = {}
    out = []
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        out.append(name if seen[name] == 1 else f"{name} ({seen[name]})")
    return out


def to_markdown(document: ExtractedDocument) -> str:
    """Return a readable rendering: each element with its citation, tables in full."""
    lines = [f"# {document.file_name}", "",
             f"Language: {document.language}. Pages: {document.page_count}. Elements: {len(document.elements)}. "
             f"For review: {', '.join(document.review) or 'none'}.", ""]  # fmt: skip
    page = None
    for element in document.elements.itertuples(index=False):
        if element.page != page:
            page = element.page
            lines += ["", f"## Page {page}", ""]
        lines += _element_markdown(document, element)
    return "\n".join(lines)


def _element_markdown(document: ExtractedDocument, element) -> list[str]:
    """Return the Markdown lines of one element row."""
    cite = f"{document.file_name}, p. {element.page}" + (
        f"-{element.last_page}" if element.last_page != element.page else ""
    )
    if element.element_type == "text":
        if element.label in ("page_header", "page_footer"):
            return []
        return [f"### {element.text}" if element.label in ("title", "section_header") else element.text, ""]
    if element.element_type in ("table", "table_of_contents"):
        what = "Table of contents" if element.element_type == "table_of_contents" else "Table"
        details = cite + (f", units: {element.units}" if element.units else "")
        details += f", confidence {element.confidence}" if element.confidence else ""
        out = [f"**{what}: {element.title or '(no title)'}** [{details}]"]
        if element.confidence_reasons:
            out.append(f"*{element.confidence_reasons}*")
        cells = document.table_cells[document.table_cells["element_id"] == element.element_id]
        grid = (
            cells.pivot(index="row", columns="col", values="text").fillna("").values.tolist() if not cells.empty else []
        )
        if grid:
            out += [
                "",
                "| " + " | ".join(str(c).replace("|", "/") for c in grid[0]) + " |",
                "|" + "---|" * len(grid[0]),
            ]
            out += ["| " + " | ".join(str(c).replace("|", "/") for c in row) + " |" for row in grid[1:]]
        return out + [""]
    if element.element_type == "chart":
        units = f", units: {element.units}" if element.units else ""
        return [f"**Chart ({element.label}): {element.title or '(no title)'}** [{cite}{units}, values not read]",
                f"*Text in the chart:* {element.text.replace(chr(10), ' / ')}", ""]  # fmt: skip
    if element.text.strip():
        return [f"*Text in a picture ({element.label}) [{cite}]:* {element.text.replace(chr(10), ' / ')}", ""]
    return []
