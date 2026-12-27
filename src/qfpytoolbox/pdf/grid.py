"""A table grid filled with the PDF's own words, from the row and column boxes a structure model found.

A grid is a list of rows, each a list of cell texts; a merged cell's text is repeated in every position it covers.
Values always come from the words, never from a model's own characters.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from qfpytoolbox.pdf.geometry import Box, centre_inside, join_words, words_inside
from qfpytoolbox.pdf.words import Word

__all__ = ["Grid", "Merge", "Placement", "grid_from_boxes", "in_band", "place_words", "split_rows", "stacked_cuts"]

Grid = list[list[str]]


@dataclass(frozen=True)
class Merge:
    """MYK-S6-22: a merged cell of a grid: its top-left position (its anchor) and how many rows and columns it covers."""

    row: int
    col: int
    row_span: int
    col_span: int


@dataclass
class Placement:
    """MYK-S6-22: a grid filled from boxes, its merged cells, and the words placed in no cell or in two cells."""

    grid: Grid
    merged: list[Merge] = field(default_factory=list)
    unplaced: list[Word] = field(default_factory=list)
    doubled: list[Word] = field(default_factory=list)


def place_words(rows: list[Box], columns: list[Box], spans: list[Box], words: list[Word]) -> Placement:
    """MYK-S6-22: :func:`grid_from_boxes` reporting every word placed in no cell or in two cells. Not built yet."""
    raise NotImplementedError("MYK-S6-22: tests first")


_VALUE = re.compile(r"^[-+−–(]?\d[\d.,]*\)?%?\*?$|^[-–—]$")


def grid_from_boxes(rows: list[Box], columns: list[Box], spans: list[Box], words: list[Word]) -> Grid:
    """Return the grid of row and column boxes (points) filled with the words whose centre each cell holds.

    A row holding two printed rows of values is cut in two (:func:`split_rows`); a spanning cell's text is repeated
    in every grid position it covers by half or more.
    """
    rows, columns = sorted(rows, key=lambda b: b[1]), sorted(columns, key=lambda b: b[0])
    cells: list[list[list[Word]]] = [[[] for _ in columns] for _ in rows]
    for word in words:
        for i, row in enumerate(rows):
            for j, column in enumerate(columns):
                if centre_inside(word, (column[0], row[1], column[2], row[3])):
                    cells[i][j].append(word)
    plan = split_rows(cells)
    text = [[join_words(in_band(cell, band)) for cell in cells[i]] for i, band in plan]
    for span in spans:
        covered = [
            (i, j)
            for i, row in enumerate(rows)
            for j, column in enumerate(columns)
            if _covered_share(span, (column[0], row[1], column[2], row[3])) > 0.5
        ]
        if len(covered) < 2:
            continue
        value = join_words(words_inside(words, span))
        for i, j in covered:
            for out_row, (source, _) in enumerate(plan):
                if source == i:
                    text[out_row][j] = value
    return text


def _covered_share(span: Sequence[float], cell: Sequence[float]) -> float:
    """Return the share of ``cell``'s area that ``span`` covers."""
    width = min(span[2], cell[2]) - max(span[0], cell[0])
    height = min(span[3], cell[3]) - max(span[1], cell[1])
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / max((cell[2] - cell[0]) * (cell[3] - cell[1]), 1e-6)


def stacked_cuts(cells: list[list[Word]]) -> list[float]:
    """Return where to cut a row whose value cell holds numbers on two separate lines, [] when none does.

    A value is never printed over two lines, so such a cell means the structure model made one row of two printed
    rows. The cuts sit between those lines.
    """
    best: list[list[float]] = []
    for words in cells:
        if not words or not all(_VALUE.match(w.text) for w in words):
            continue
        if not any(character.isdigit() for w in words for character in w.text):
            continue
        lines: list[list[float]] = []
        for word in sorted(words, key=lambda w: w.centre[1]):
            if lines and word.top < lines[-1][1] - 0.3 * word.height:  # overlaps the line above: same line
                lines[-1][1] = max(lines[-1][1], word.bottom)
            else:
                lines.append([word.top, word.bottom])
        if len(lines) > len(best) + 1:
            best = lines
    return [(above[1] + below[0]) / 2 for above, below in zip(best, best[1:], strict=False)]


def split_rows(rows_cells: list[list[list[Word] | None]]) -> list[tuple[int, tuple[float, float] | None]]:
    """Return, per output row, its source row and vertical band ``(top, bottom)``, None when kept whole.

    ``rows_cells`` holds per row and column the cell's words (None for a position a multi-row cell owns).
    """
    out: list[tuple[int, tuple[float, float] | None]] = []
    for index, cells in enumerate(rows_cells):
        cuts = stacked_cuts([cell for cell in cells if cell])
        if not cuts:
            out.append((index, None))
            continue
        edges = [-1e9, *cuts, 1e9]
        out += [(index, (edges[k], edges[k + 1])) for k in range(len(edges) - 1)]
    return out


def in_band(words: list[Word], band: tuple[float, float] | None) -> list[Word]:
    """Return the words whose vertical centre lies in ``band`` (all of them when None)."""
    return words if band is None else [w for w in words if band[0] <= w.centre[1] < band[1]]
