"""MYK-S6-22: a ruled table's cells, merged cells included, from the lines drawn on the page.

A table whose every cell is drawn needs no model: its lines give the cells exactly. The lines inside the table's box
are snapped to grid lines; each pair of neighbouring grid lines bounds an elementary cell, and neighbouring
elementary cells with no line drawn between them are one merged cell. The lines are used only when they give a whole
table; otherwise :func:`read_lattice` returns None and the structure model reads the table, as before:

- the outer frame is drawn (each side at least :data:`FRAME_DRAWN` of its length);
- at least 2 rows and 2 columns;
- every merged cell is a rectangle;
- every word of the box lies inside the frame;
- no cell holds, on one printed line, words further apart than :data:`COLUMN_GAP` times their height (printed
  columns with no line between them: a frame drawn round a table that is not ruled inside);
- no cell holding a number spans rows that a cell beside it splits differently (boxes drawn inside the cells, whose
  edges are not the printed rows: the value would be copied into two rows);
- no two cells of one row each hold :data:`VALUE_LINES` or more printed lines of numbers (rows printed with no line
  between them).

A merged cell whose words are numbers each lying wholly inside a different one of its elementary cells is split: the
border between them is missing from the PDF, not absent from the printed table.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, field

from qfpytoolbox.pdf.geometry import Box, group_lines, join_words, words_inside
from qfpytoolbox.pdf.grid import Grid, Merge
from qfpytoolbox.pdf.words import Word

__all__ = ["COLUMN_GAP", "FRAME_DRAWN", "Lattice", "read_lattice"]

THIN = 2.0  # points: a ruling thinner than this is a line
JOIN = 5.0  # points: grid lines closer than this are one (a border drawn as a thin filled rectangle gives two)
BORDER_DRAWN = 0.8  # share of a border lines must cover for it to be drawn
FRAME_DRAWN = 0.9  # share of each side of the frame lines must cover
COLUMN_GAP = 3.0  # word heights: a wider gap on one line of a cell means two printed columns
VALUE_LINES = 3  # printed lines of numbers in one cell, in two cells of one row: the rows are not ruled
INSIDE = 1.0  # points: a word may pass its elementary cell's border by this much and still lie inside it
_VALUE = re.compile(r"^[-+−–]?\(?\d[\d.,]*\)?%?\*?$")
_VALUE_PART = re.compile(r"^(?:[-+−–]?\(?\d[\d.,]*\)?%?\*?|%)$")


@dataclass
class Lattice:
    """A table read from its lines: its grid (a merged cell's text in every position it covers) and merged cells."""

    grid: Grid
    merged: list[Merge] = field(default_factory=list)


def read_lattice(box: Box, rulings: Sequence[Box], words: list[Word]) -> Lattice | None:
    """Return the table inside ``box`` read from its ruling lines, None when the lines do not give a whole table."""
    horizontal, vertical = _lines(box, rulings)
    ys, xs = _edges([y for y, _, _ in horizontal]), _edges([x for x, _, _ in vertical])
    if len(ys) < 3 or len(xs) < 3:
        return None
    rules_h, rules_v = _snapped(horizontal, ys), _snapped(vertical, xs)
    sides = (_drawn(rules_h, ys[0], xs[0], xs[-1]), _drawn(rules_h, ys[-1], xs[0], xs[-1]),
             _drawn(rules_v, xs[0], ys[0], ys[-1]), _drawn(rules_v, xs[-1], ys[0], ys[-1]))  # fmt: skip
    if min(sides) < FRAME_DRAWN:
        return None
    inside_words = words_inside(words, box, margin=1)
    rows, cols = len(ys) - 1, len(xs) - 1
    parent = list(range(rows * cols))

    def find(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for i in range(rows):
        for j in range(cols):
            if j + 1 < cols and _drawn(rules_v, xs[j + 1], ys[i], ys[i + 1]) < BORDER_DRAWN:
                parent[find(i * cols + j)] = find(i * cols + j + 1)
            if i + 1 < rows and _drawn(rules_h, ys[i + 1], xs[j], xs[j + 1]) < BORDER_DRAWN:
                parent[find(i * cols + j)] = find((i + 1) * cols + j)
    groups: dict[int, list[tuple[int, int]]] = {}
    for i in range(rows):
        for j in range(cols):
            groups.setdefault(find(i * cols + j), []).append((i, j))
    regions: dict[int, Merge] = {}
    for root, members in groups.items():
        top, left = min(i for i, _ in members), min(j for _, j in members)
        bottom, right = max(i for i, _ in members), max(j for _, j in members)
        if (bottom - top + 1) * (right - left + 1) != len(members):
            return None
        regions[root] = Merge(top, left, bottom - top + 1, right - left + 1)
    placed: dict[int, list[Word]] = {root: [] for root in regions}
    for word in inside_words:
        x, y = word.centre
        if not (xs[0] <= x <= xs[-1] and ys[0] <= y <= ys[-1]):
            return None
        i, j = min(bisect_right(ys, y) - 1, rows - 1), min(bisect_right(xs, x) - 1, cols - 1)
        placed[find(i * cols + j)].append(word)
    cells = [part for root, region in regions.items() for part in _split(region, placed[root], xs, ys)]
    if any(_columns_inside(cell_words) for _, cell_words in cells):
        return None
    stacked = [region for region, cell_words in cells if _value_lines(cell_words) >= VALUE_LINES]
    if any(_share_a_row(a, b) for k, a in enumerate(stacked) for b in stacked[k + 1 :]):
        return None
    if any(_staggered(a, b) and (_holds_value(wa) or _holds_value(wb)) for a, wa in cells for b, wb in cells):
        return None
    grid: Grid = [["" for _ in range(cols)] for _ in range(rows)]
    merged = []
    for region, cell_words in cells:
        value = join_words(cell_words)
        for i in range(region.row, region.row + region.row_span):
            for j in range(region.col, region.col + region.col_span):
                grid[i][j] = value
        if region.row_span > 1 or region.col_span > 1:
            merged.append(region)
    return Lattice(grid, sorted(merged, key=lambda m: (m.row, m.col)))


def _lines(box: Box, rulings: Sequence[Box]) -> tuple[list[tuple], list[tuple]]:
    """Return the horizontal ``(y, x0, x1)`` and vertical ``(x, y0, y1)`` lines inside ``box``, clipped to it."""
    x0, top, x1, bottom = box[0] - THIN, box[1] - THIN, box[2] + THIN, box[3] + THIN
    horizontal, vertical = [], []
    for left, upper, right, lower in rulings:
        if right < x0 or left > x1 or lower < top or upper > bottom:
            continue
        if lower - upper < THIN and right - left >= THIN:
            horizontal.append(((upper + lower) / 2, max(left, x0), min(right, x1)))
        elif right - left < THIN and lower - upper >= THIN:
            vertical.append(((left + right) / 2, max(upper, top), min(lower, bottom)))
    return horizontal, vertical


def _edges(positions: list[float]) -> list[float]:
    """Return the grid lines of line positions: positions closer than :data:`JOIN` are one line, at their mean."""
    edges: list[list[float]] = []
    for value in sorted(positions):
        if edges and value - edges[-1][-1] < JOIN:
            edges[-1].append(value)
        else:
            edges.append([value])
    return [sum(group) / len(group) for group in edges]


def _snapped(lines: list[tuple], edges: list[float]) -> dict[int, list[tuple[float, float]]]:
    """Return each grid line's drawn intervals, from the lines snapped to their nearest grid line."""
    out: dict[int, list[tuple[float, float]]] = {}
    for position, start, end in lines:
        k = min(range(len(edges)), key=lambda n: abs(edges[n] - position))
        out.setdefault(k, []).append((start, end))
    return {k: _union(v) for k, v in out.items()} | {"edges": edges}  # type: ignore[dict-item]


def _union(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return intervals joined where they overlap or are less than :data:`THIN` apart."""
    out: list[list[float]] = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1] + THIN:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return [(a, b) for a, b in out]


def _drawn(rules: dict, position: float, start: float, end: float) -> float:
    """Return the share of ``[start, end]`` the lines drawn on the grid line at ``position`` cover."""
    edges = rules["edges"]
    k = min(range(len(edges)), key=lambda n: abs(edges[n] - position))
    length = max(end - start, 1e-6)
    covered = sum(max(0.0, min(b, end) - max(a, start)) for a, b in rules.get(k, []))
    return min(1.0, covered / length)


def _columns_inside(words: list[Word]) -> bool:
    """Return True when one printed line of a cell holds words further apart than :data:`COLUMN_GAP` heights.

    A glyph with no width (a damaged text layer draws some letters apart from their word) is not a word here."""
    for line in group_lines([word for word in words if word.width >= 0.5]):
        ordered = sorted(line, key=lambda w: w.x0)
        for left, right in zip(ordered, ordered[1:], strict=False):
            if right.x0 - left.x1 > COLUMN_GAP * max(left.height, right.height, 1):
                return True
    return False


def _split(region: Merge, cell_words: list[Word], xs: list[float], ys: list[float]) -> list[tuple[Merge, list[Word]]]:
    """Return a merged cell as its elementary cells when its words are numbers each wholly inside a different one."""
    if region.row_span == 1 and region.col_span == 1:
        return [(region, cell_words)]
    homes: dict[tuple[int, int], list[Word]] = {}
    for word in cell_words:
        home = [(i, j) for i in range(region.row, region.row + region.row_span)
                for j in range(region.col, region.col + region.col_span)
                if xs[j] - INSIDE <= word.x0 and word.x1 <= xs[j + 1] + INSIDE
                and ys[i] - INSIDE <= word.top and word.bottom <= ys[i + 1] + INSIDE]  # fmt: skip
        if not _VALUE.match(word.text) or len(home) != 1:
            return [(region, cell_words)]
        homes.setdefault(home[0], []).append(word)
    if len(homes) < 2:
        return [(region, cell_words)]
    return [(Merge(i, j, 1, 1), homes.get((i, j), []))
            for i in range(region.row, region.row + region.row_span)
            for j in range(region.col, region.col + region.col_span)]  # fmt: skip


def _value_lines(words: list[Word]) -> int:
    """Return how many printed lines of a cell hold numbers only (a "%" sign apart)."""
    return sum(
        1
        for line in group_lines(words)
        if all(_VALUE_PART.match(word.text) for word in line) and any(_VALUE.match(word.text) for word in line)
    )


def _share_a_row(a: Merge, b: Merge) -> bool:
    """Return True when two cells cover a common row."""
    return a.row < b.row + b.row_span and b.row < a.row + a.row_span


def _staggered(a: Merge, b: Merge) -> bool:
    """Return True when ``b`` is right beside ``a`` and their rows overlap with neither covering the other's."""
    if a.col + a.col_span != b.col:
        return False
    a_end, b_end = a.row + a.row_span, b.row + b.row_span
    overlap = a.row < b_end and b.row < a_end
    return overlap and not (a.row <= b.row and b_end <= a_end) and not (b.row <= a.row and a_end <= b_end)


def _holds_value(words: list[Word]) -> bool:
    """Return True when a cell holds a number."""
    return any(_VALUE.match(word.text) for word in words)
