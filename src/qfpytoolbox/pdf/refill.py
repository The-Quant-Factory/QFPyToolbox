"""Refill a table structure (cells with spans, no positions) from the PDF's own words.

Each structure cell is matched to a printed phrase with the same text, which gives its row a vertical band and its
column a horizontal band. Every word then goes to the cell whose bands hold its centre; a merged cell covers all the
bands it spans. The header check uses it to place a grid's rows and columns on the page.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from qfpytoolbox.pdf.geometry import Box, group_lines, join_words, split_phrases, text_tokens, words_inside
from qfpytoolbox.pdf.grid import Grid, in_band, split_rows
from qfpytoolbox.pdf.words import Word

__all__ = ["Cell", "Phrase", "RefillReport", "page_phrases", "refill"]


@dataclass(frozen=True)
class Cell:
    """A structure cell: its top-left grid position, spans and text."""

    row: int
    col: int
    rowspan: int
    colspan: int
    text: str


@dataclass(frozen=True)
class Phrase:
    """A run of printed words on one line (one visual cell) and its normalised text."""

    words: tuple[Word, ...]
    text: str
    x0: float
    top: float
    x1: float
    bottom: float

    @property
    def centre(self) -> tuple[float, float]:
        """The phrase box's centre ``(x, y)``."""
        return (self.x0 + self.x1) / 2, (self.top + self.bottom) / 2


@dataclass
class RefillReport:
    """How the refill went: anchored cells, words left out, and the band edges found (None when it failed)."""

    anchored: int
    cells: int
    words: int
    unplaced_words: int
    x_edges: list[float] | None = None
    y_edges: list[float] | None = None


@dataclass
class _Anchors:
    """The phrases used as anchors and the extents they give each single row and column."""

    used: set[int] = field(default_factory=set)
    row_y: dict[int, list[tuple[float, float]]] = field(default_factory=dict)
    col_x: dict[int, list[tuple[float, float]]] = field(default_factory=dict)

    def add(self, cell: Cell, index: int, phrase: Phrase) -> None:
        """Anchor ``cell`` on the phrase at ``index``."""
        self.used.add(index)
        if cell.rowspan == 1:
            self.row_y.setdefault(cell.row, []).append((phrase.top, phrase.bottom))
        if cell.colspan == 1:
            self.col_x.setdefault(cell.col, []).append((phrase.x0, phrase.x1))

    def edges(self, rows: int, cols: int, box: Sequence[float]) -> tuple[list[float] | None, list[float] | None]:
        """Return the row and column band edges the anchors give (None when fewer than two bands are anchored)."""
        y_edges = _edges([_extent(self.row_y.get(i)) for i in range(rows)], box[1], box[3])
        x_edges = _edges([_extent(self.col_x.get(j)) for j in range(cols)], box[0], box[2])
        return y_edges, x_edges


def normalise(text: str) -> str:
    """Return ``text`` folded for matching: NFKC, case-folded, letters and digits only."""
    return "".join(ch for ch in unicodedata.normalize("NFKC", text or "").casefold() if ch.isalnum())


def page_phrases(words: Sequence[Word]) -> list[Phrase]:
    """Return the words grouped into phrases, lines top to bottom, phrases left to right."""
    out = []
    for line in group_lines(words):
        for run in split_phrases(line):
            out.append(Phrase(tuple(run), normalise(join_words(run)), min(w.x0 for w in run),
                              min(w.top for w in run), max(w.x1 for w in run), max(w.bottom for w in run)))  # fmt: skip
    return out


def refill(cells: list[Cell], words: list[Word], box: Box) -> tuple[Grid, RefillReport]:
    """Return the grid of a structure refilled from the words inside ``box``, spans repeated, and a report."""
    inside = words_inside(words, box)
    phrases = page_phrases(inside)
    if not cells or not phrases:
        return [], RefillReport(0, len(cells), len(inside), len(inside))
    rows = max(c.row + c.rowspan for c in cells)
    cols = max(c.col + c.colspan for c in cells)
    anchors = _anchor_cells(cells, phrases, rows, cols, box)
    y_edges, x_edges = anchors.edges(rows, cols, box)
    if y_edges is None or x_edges is None:
        return [], RefillReport(len(anchors.used), len(cells), len(inside), len(inside))
    bucket, unplaced = _place_words(cells, inside, phrases, x_edges, y_edges)
    grid = _grid_of(cells, bucket, rows, cols)
    return grid, RefillReport(len(anchors.used), len(cells), len(inside), unplaced, x_edges, y_edges)


def _anchor_cells(cells: list[Cell], phrases: list[Phrase], rows: int, cols: int, box: Sequence[float]) -> _Anchors:
    """Anchor the cells on phrases of the same text, in two passes.

    First pass: texts printed once in the structure and once on the page, so a repeated value cannot anchor on the
    wrong occurrence. Second pass: the other cells, each only within the bands the first pass anchored for it.
    """
    anchors = _Anchors()
    texts = [normalise(cell.text) for cell in cells]
    in_cells = Counter(text for text in texts if text)
    in_page = Counter(phrase.text for phrase in phrases)
    pending = []
    for cell, target in zip(cells, texts, strict=False):
        if not target:
            continue
        if in_cells[target] == 1 and in_page[target] == 1:
            index = next(k for k, phrase in enumerate(phrases) if phrase.text == target)
            anchors.add(cell, index, phrases[index])
        else:
            pending.append((cell, target))
    y_edges, x_edges = anchors.edges(rows, cols, box)
    sure_rows, sure_cols = set(anchors.row_y), set(anchors.col_x)
    for cell, target in sorted(pending, key=lambda item: (item[0].row, item[0].col)):
        found = _second_pass_match(cell, target, phrases, anchors.used, (x_edges, y_edges), (sure_cols, sure_rows))
        if found is not None:
            anchors.add(cell, found, phrases[found])
    return anchors


def _second_pass_match(cell: Cell, target: str, phrases: list[Phrase], used: set[int], edges: tuple, sure: tuple):
    """Return the index of the phrase best matching a cell within its expected bands (score 0.8 or more), or None.

    On a tie the nearer phrase wins, so an interpolated band is not stretched to a far occurrence; a phrase more
    than one and a half band widths from an interpolated column belongs to another column.
    """
    (x_edges, y_edges), (sure_cols, sure_rows) = edges, sure
    expected_x = (x_edges[cell.col] + x_edges[cell.col + cell.colspan]) / 2 if x_edges else None
    expected_y = (y_edges[cell.row] + y_edges[cell.row + cell.rowspan]) / 2 if y_edges else None
    best, best_score = None, (0.0, 0.0)
    for index, phrase in enumerate(phrases):
        if index in used:
            continue
        cx, cy = phrase.centre
        if y_edges and cell.row in sure_rows and not y_edges[cell.row] <= cy < y_edges[cell.row + cell.rowspan]:
            continue
        if x_edges and cell.col in sure_cols and not x_edges[cell.col] <= cx < x_edges[cell.col + cell.colspan]:
            continue
        if x_edges and cell.col not in sure_cols and cell.colspan == 1:
            width = x_edges[cell.col + 1] - x_edges[cell.col]
            if abs(cx - expected_x) > max(1.5 * width, 20):
                continue
        score = 1.0 if phrase.text == target else SequenceMatcher(None, phrase.text, target).ratio()
        distance = (abs(cx - expected_x) if expected_x is not None else 0.0) + (
            abs(cy - expected_y) if expected_y is not None else 0.0
        )
        if (score, -distance) > best_score:
            best, best_score = index, (score, -distance)
    return best if best is not None and best_score[0] >= 0.8 else None


def _place_words(cells: list[Cell], words: list[Word], phrases: list[Phrase], x_edges: list[float],
                 y_edges: list[float]) -> tuple[dict[tuple[int, int], list[Word]], int]:  # fmt: skip
    """Put each word in the cell whose bands hold its centre; return the cells' words and how many fell nowhere.

    The words of a text phrase are placed by the phrase's centre (a header wider than its column stays whole);
    numbers word by word. A word the structure wrote in the cell just above or below, and not in its own, goes there.
    """
    rows, cols = len(y_edges) - 1, len(x_edges) - 1
    owner = {
        (c.row + di, c.col + dj): (c.row, c.col) for c in cells for di in range(c.rowspan) for dj in range(c.colspan)
    }
    cell_tokens = {(c.row, c.col): set(text_tokens(c.text)) for c in cells}
    phrase_x = {}
    for phrase in phrases:
        if len(phrase.words) > 1 and not any(ch.isdigit() for w in phrase.words for ch in w.text):
            for word in phrase.words:
                phrase_x[id(word)] = phrase.centre[0]
    bucket: dict[tuple[int, int], list[Word]] = {}
    unplaced = 0
    for word in words:
        cx, cy = phrase_x.get(id(word), word.centre[0]), word.centre[1]
        i = next(k for k in range(rows) if y_edges[k] <= cy < y_edges[k + 1])
        j = next(k for k in range(cols) if x_edges[k] <= cx < x_edges[k + 1])
        key = owner.get((i, j))
        if key is None:
            unplaced += 1
            continue
        letters = [token for token in text_tokens(word.text) if not token.isdigit()]
        if letters and not set(letters) & cell_tokens.get(key, set()):
            near = {owner.get((i + step, j)) for step in (-1, 1)} - {None, key}
            near = [k for k in near if set(letters) <= cell_tokens.get(k, set())]
            if len(near) == 1:
                key = near[0]
        bucket.setdefault(key, []).append(word)
    return bucket, unplaced


def _grid_of(cells: list[Cell], bucket: dict[tuple[int, int], list[Word]], rows: int, cols: int) -> Grid:
    """Return the grid of the placed words: a row holding two printed rows of values is cut in two, a merged cell's
    text repeated in every position it covers."""
    single = {(c.row, c.col) for c in cells if c.rowspan == 1}
    plan = split_rows(
        [[bucket.get((i, j), []) if (i, j) in single else None for j in range(cols)] for i in range(rows)]
    )
    full = {}
    for cell in cells:
        text = join_words(bucket.get((cell.row, cell.col), []))
        for di in range(cell.rowspan):
            for dj in range(cell.colspan):
                full[(cell.row + di, cell.col + dj)] = (text, (cell.row, cell.col))
    grid = []
    for i, band in plan:
        row = []
        for j in range(cols):
            text, key = full.get((i, j), ("", None))
            if band is not None and key in single:
                text = join_words(in_band(bucket.get(key, []), band))
            row.append(text)
        grid.append(row)
    return grid


def _extent(spans: list[tuple[float, float]] | None) -> tuple[float, float] | None:
    """Return the extent covering a band's spans, None when there is none.

    With three spans or more, a span not overlapping the median one is left out: a cell anchored on the same text
    printed elsewhere (a model splitting a title into cells whose words the page also prints alone) must not stretch
    its band over its neighbours.
    """
    if not spans:
        return None
    if len(spans) >= 3:
        middle = sorted(spans, key=lambda s: s[0] + s[1])[len(spans) // 2]
        spans = [s for s in spans if s[0] <= middle[1] and s[1] >= middle[0]]
    return min(a for a, _ in spans), max(b for _, b in spans)


def _edges(extents: list[tuple[float, float] | None], start: float, end: float) -> list[float] | None:
    """Return band boundaries from per-band extents (None: no anchor); None when fewer than two bands are anchored.

    A boundary sits in the white gap between two neighbours' text, or halfway between their centres when they
    overlap; next to an unanchored band it sits just outside the anchored text.
    """
    centres = _interpolate([None if e is None else (e[0] + e[1]) / 2 for e in extents])
    if centres is None:
        return None
    edges = [start - 50]
    for index in range(len(extents) - 1):
        first, second = extents[index], extents[index + 1]
        if first is not None and second is not None and first[1] <= second[0]:
            edges.append((first[1] + second[0]) / 2)
        elif first is None and second is not None:
            edges.append(second[0] - 0.5)
        elif second is None and first is not None:
            edges.append(first[1] + 0.5)
        else:
            edges.append((centres[index] + centres[index + 1]) / 2)
    edges.append(end + 50)
    return edges


def _interpolate(values: list[float | None]) -> list[float] | None:
    """Return the values with missing ones interpolated linearly; None when fewer than two are known."""
    known = [(i, v) for i, v in enumerate(values) if v is not None]
    if len(known) < 2:
        return None if len(values) > 1 or not known else [known[0][1]]
    out = list(values)
    for index in range(len(out)):
        if out[index] is not None:
            continue
        before = [(k, v) for k, v in known if k < index]
        after = [(k, v) for k, v in known if k > index]
        (a, value_a), (b, value_b) = (before[-1] if before else after[0]), (after[0] if after else before[-1])
        if a == b:
            (a, value_a), (b, value_b) = (known[-2], known[-1]) if not after else (known[0], known[1])
        out[index] = value_a + (value_b - value_a) * (index - a) / (b - a)
    return out
