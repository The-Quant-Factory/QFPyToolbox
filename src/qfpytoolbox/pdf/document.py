"""The result of an extraction: :class:`ExtractedDocument`, an :class:`~qfpytoolbox.dataset.iDataSet` saved with
:func:`~qfpytoolbox.dataset.write_dataset` (three Arrow tables and a JSON file).

- ``pages``: one row a page: ``page, kind, width_pt, height_pt, angle, script, words_from, arabic_damage,
  review_reasons``. ``arabic_damage`` is the share of the page's Arabic words that cannot be whole words (see
  :mod:`~qfpytoolbox.pdf.arabic_damage`), empty for a page without Arabic.
- ``elements``: one row an element, in reading order: ``element_id, page, last_page, element_type, label, x0, top,
  x1, bottom, text, title, units, units_from, confidence, confidence_reasons, words_from, in_review``.
  A table continued over a page break is one element from ``page`` to ``last_page``.
- ``table_cells``: one row a table cell: ``element_id, row, col, text, is_header``.

Boxes are PDF points with a top-left origin. Reasons are joined with ``"; "``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from qfpytoolbox.dataset import iDataSet
from qfpytoolbox.pdf.assembly import Element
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
CELL_COLUMNS = ["element_id", "row", "col", "text", "is_header"]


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
    cells = [
        {"element_id": e.element_id, "row": i, "col": j, "text": text, "is_header": i < e.header_rows}
        for e in elements
        if e.element_type in ("table", "table_of_contents")
        for i, row in enumerate(e.grid)
        for j, text in enumerate(row)
    ]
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
    """MYK-S6-22: one table's grid with each merged cell's text in every position it covers. Not built yet."""
    raise NotImplementedError("MYK-S6-22: tests first")


def table_frame(document: ExtractedDocument, element_id: str) -> pd.DataFrame:
    """Return one table as a DataFrame: its header rows joined into column names, its body rows as rows."""
    cells = document.table_cells[document.table_cells["element_id"] == element_id]
    if cells.empty:
        raise KeyError(f"no table {element_id!r} in {document.file_name!r}")
    grid = cells.pivot(index="row", columns="col", values="text").fillna("")
    header_rows = sorted(cells.loc[cells["is_header"].astype(bool), "row"].unique())
    names = [
        " / ".join(dict.fromkeys(str(grid.at[r, c]) for r in header_rows if str(grid.at[r, c]).strip()))
        or f"column_{c}"
        for c in grid.columns
    ]
    body = grid.drop(index=header_rows).reset_index(drop=True)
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
