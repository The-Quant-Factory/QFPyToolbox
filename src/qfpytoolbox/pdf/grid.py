"""A table grid filled with the PDF's own words, from the row and column boxes a structure model found.

A grid is a list of rows, each a list of cell texts; a merged cell's text is repeated in every position it covers.
Values always come from the words, never from a model's own characters.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from qfpytoolbox.pdf.geometry import Box, centre_inside, group_lines, join_words, split_phrases, words_inside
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


def place_words(
    rows: list[Box],
    columns: list[Box],
    spans: list[Box],
    words: list[Word],
    rulings: Sequence[Box] = (),
    seams: Sequence[Box] = (),
) -> Placement:
    """Return the grid of row and column boxes (points) filled with the words whose centre each cell holds, its merged
    cells, and the words placed in no cell or in two cells (MYK-S6-22).

    A word between two row boxes goes to the one-position cell box the model drew around it (:func:`_claim_gap_words`).
    A word inside two overlapping row (or column) boxes goes to the one it sits deepest in; a row box whose words all
    sit deeper in another is the model's duplicate (:func:`_without_duplicate_rows`).
    A model row holding a title line and the line under it is cut between them, the title a merged cell over its
    columns (:func:`_printed_rows`). A row holding two printed rows of values is cut in two (:func:`split_rows`).
    A spanning cell the model drew twice
    counts once (:func:`_one_box_per_cell`); one over several rows that a drawn line crosses between them is no cell
    (:func:`_crossed_by_a_line`, ``seams`` are rulings no reader sees). A spanning cell's text goes to every grid position it covers by half or
    more; a position two spanning cells cover goes to the one covering it most.
    A spanning cell that keeps a rectangle of positions is a merged cell. Words are checked within the grid's outline
    (the rows' and columns' extent): one in no cell is unplaced (it sat between two row boxes), one in the text of two
    cells is doubled (two spanning cells overlapping it).
    """
    rows, columns = sorted(rows, key=lambda b: b[1]), sorted(columns, key=lambda b: b[0])
    rows = _without_duplicate_rows(rows, words)
    rows, titles = _printed_rows(rows, columns, words)
    rows = _wrapped_rows(rows, columns, words, rulings, seams)
    spans = [*spans, *titles]
    cells: list[list[list[Word]]] = [[[] for _ in columns] for _ in rows]
    for word in words:
        i, j = (
            _deepest(word.centre[1], [(r[1], r[3]) for r in rows]),
            _deepest(word.centre[0], [(c[0], c[2]) for c in columns]),
        )
        if i is not None and j is not None:
            cells[i][j].append(word)
    _claim_gap_words(rows, columns, spans, words, cells)
    plan = split_rows(cells)
    text = [[join_words(in_band(cell, band)) for cell in cells[i]] for i, band in plan]
    spans = [span for span in _one_box_per_cell(rows, columns, spans, words, cells)
             if not _crossed_by_a_line(span, rows, rulings, seams) and not _separate_cells(span, rows, columns, cells)]  # fmt: skip
    owner: dict[tuple[int, int], tuple[float, int]] = {}
    for k, span in enumerate(spans):
        shares = {
            (i, j): _covered_share(span, (column[0], row[1], column[2], row[3]))
            for i, row in enumerate(rows)
            for j, column in enumerate(columns)
        }
        covered = _covered(span, rows, columns, cells)
        if len(covered) < 2:
            continue
        for position in covered:
            if position not in owner or shares[position] > owner[position][0]:
                owner[position] = (shares[position], k)
    owned: dict[int, list[tuple[int, int]]] = {}
    for position, (_, k) in owner.items():
        owned.setdefault(k, []).append(position)
    uses: dict[int, int] = {id(word): 0 for word in words}
    merged: list[Merge] = []
    for k, positions in owned.items():
        if len(positions) < 2:
            for i, j in positions:
                del owner[(i, j)]
            continue
        inside = words_inside(words, spans[k])
        held = {id(w) for w in inside}
        inside += [w for i, j in positions for w in cells[i][j] if id(w) not in held]
        value = join_words(inside)
        for word in inside:
            uses[id(word)] += 1
        for i, j in positions:
            for out_row, (source, _) in enumerate(plan):
                if source == i:
                    text[out_row][j] = value
        merge = _rectangle(positions, plan)
        if merge:
            merged.append(merge)
    for i, row_cells in enumerate(cells):
        for j, cell in enumerate(row_cells):
            if (i, j) not in owner:
                for word in cell:
                    uses[id(word)] += 1
    outline = (min(c[0] for c in columns), min(r[1] for r in rows), max(c[2] for c in columns),
               max(r[3] for r in rows)) if rows and columns else None  # fmt: skip
    unplaced = [w for w in words if uses[id(w)] == 0 and outline and centre_inside(w, outline)]
    doubled = [w for w in words if uses[id(w)] > 1]
    return Placement(text, sorted(merged, key=lambda m: (m.row, m.col)), unplaced, doubled)


def _covered(span: Box, rows: list[Box], columns: list[Box], cells: list[list[list[Word]]]) -> list[tuple[int, int]]:
    """Return the grid positions a spanning box covers by more than half, leaving out a position whose own words all
    lie outside the box: they are another cell's (Repères p. 2: a box over a title line reaching half-way down the
    year line under it), unless one of them continues a phrase of a position kept (census p. 12: "communes" after
    "Number of")."""
    shared = [(i, j) for i, row in enumerate(rows) for j, column in enumerate(columns)
              if _covered_share(span, (column[0], row[1], column[2], row[3])) > 0.5]  # fmt: skip
    kept = [(i, j) for i, j in shared if not cells[i][j] or any(centre_inside(w, span) for w in cells[i][j])]
    held = [w for i, j in kept for w in cells[i][j]]
    more = []
    for i, j in shared:
        if (i, j) in kept:
            continue
        own = {id(w) for w in cells[i][j]}
        for line in group_lines([*held, *cells[i][j]]):
            if any(any(id(w) in own for w in phrase) and any(id(w) not in own for w in phrase)
                   for phrase in split_phrases(line)):  # fmt: skip
                more.append((i, j))
                break
    return sorted([*kept, *more])


def _separate_cells(span: Box, rows: list[Box], columns: list[Box], cells: list[list[list[Word]]]) -> bool:
    """Return True when every line of a spanning box's words, in the positions it covers, holds phrases printed apart
    in different columns: those are separate cells, not one merged cell (census p. 12: a box over the sub-headers
    "Total" and "Rural"). A line of one phrase keeps the box (census p. 78: "2025" over Area and Number)."""
    bands = [(c[0], c[2]) for c in columns]
    held = [w for i, j in _covered(span, rows, columns, cells) for w in cells[i][j] if centre_inside(w, span)]
    lines = group_lines(held)
    for line in lines:
        homes = set()
        for phrase in split_phrases(line):
            reach = {_deepest(w.centre[0], bands) for w in phrase}
            if len(reach) == 1 and None not in reach:
                homes |= reach
        if len(homes) < 2:
            return False
    return bool(lines)


def _deepest(position: float, bands: list[tuple[float, float]]) -> int | None:
    """Return the index of the band holding ``position`` furthest from its edges, None when none holds it."""
    best, depth = None, -1.0
    for k, (low, high) in enumerate(bands):
        if low <= position <= high and min(position - low, high - position) > depth:
            best, depth = k, min(position - low, high - position)
    return best


def _without_duplicate_rows(rows: list[Box], words: list[Word]) -> list[Box]:
    """Return the row boxes less those the model drew twice: a box whose words all sit deeper in another box (census
    p. 15: Taourirt's line in 297-308 and 306-317). A box over empty space is kept."""
    bands = [(r[1], r[3]) for r in rows]
    inside = [w for w in words if any(r[0] <= w.centre[0] <= r[2] for r in rows)]
    used = {_deepest(w.centre[1], bands) for w in inside}
    held = {k for k, (top, bottom) in enumerate(bands) for w in inside if top <= w.centre[1] <= bottom}
    return [row for k, row in enumerate(rows) if k in used or k not in held]


def _claim_gap_words(
    rows: list[Box], columns: list[Box], spans: list[Box], words: list[Word], cells: list[list[list[Word]]]
) -> None:
    """Put each word lying between two row boxes into the cell whose model box holds it, when that box covers one grid
    position only (the cell's real extent; a box over several is a merged cell and takes its words itself).

    Census p. 15: the row box holds a header's first line, each cell's box the whole two-line band; the second line
    lay between two row boxes, in no cell. A word no box claims stays in no cell (N38).
    """
    in_rows = {id(w) for row in cells for cell in row for w in cell}
    for span in spans:
        covered = [(i, j) for i, row in enumerate(rows) for j, column in enumerate(columns)
                   if _covered_share(span, (column[0], row[1], column[2], row[3])) > 0.5]  # fmt: skip
        if len(covered) != 1:
            continue
        i, j = covered[0]
        column = columns[j]
        for word in words_inside(words, span):
            if id(word) not in in_rows and column[0] <= word.centre[0] < column[2]:
                cells[i][j].append(word)
                in_rows.add(id(word))


def _printed_rows(rows: list[Box], columns: list[Box], words: list[Word]) -> tuple[list[Box], list[Box]]:
    """Return the row boxes with each model row that holds several printed rows cut between them, and a spanning box
    over each title so found.

    The evidence: a title phrase runs across column borders, and a later line of the row holds two or more separate
    phrases inside the title's columns (Repères p. 2: "Situation from January to September" over "2025", "2026",
    "Var %"). The cut goes just above that line, so a title wrapped over two lines stays one cell; below it, two
    lines that each have words in separate columns are cut apart (body rows the model left in the header row). Cells
    centred on different lines (census p. 18) give no evidence: under a title comes only its own continuation.
    """

    def column_of(word: Word) -> int | None:
        return next((j for j, c in enumerate(columns) if c[0] <= word.centre[0] < c[2]), None)

    def reach(phrase: list[Word]) -> tuple[int, int]:
        found = [column_of(w) for w in phrase]
        return min(found), max(found)

    out: list[Box] = []
    titles: list[Box] = []
    for row in rows:
        inside = [w for w in words if row[1] <= w.centre[1] < row[3] and column_of(w) is not None]
        lines = sorted(group_lines(inside), key=lambda line: min(w.centre[1] for w in line))
        phrases = [split_phrases(line) for line in lines]
        found: dict[int, list[tuple[int, int]]] = {}  # line just under a title block -> the titles' column ranges
        for k, line_phrases in enumerate(phrases):
            for phrase in line_phrases:
                first, last = reach(phrase)
                if first == last or not any(sum(ch.isalpha() for ch in w.text) >= 2 for w in phrase):
                    continue
                under = next((m for m in range(k + 1, len(lines))
                              if sum(first <= a and b <= last for a, b in map(reach, phrases[m])) >= 2), None)  # fmt: skip
                if under is not None:
                    found.setdefault(under, []).append((first, last))
        if not found:
            out.append(row)
            continue
        spread = [len({column_of(w) for w in line}) >= 2 for line in lines]
        start = min(found)
        cuts = sorted(set(found) | {m for m in range(start + 1, len(lines)) if spread[m - 1] and spread[m]})
        top = row[1]
        for m in [*cuts, len(lines)]:
            bottom = (
                row[3]
                if m == len(lines)
                else (max(w.centre[1] for w in lines[m - 1]) + min(w.centre[1] for w in lines[m])) / 2
            )
            out.append((row[0], top, row[2], bottom))
            for first, last in found.get(m, []):
                titles.append((columns[first][0], top, columns[last][2], bottom))
            top = bottom
    return out, titles  # fmt: skip


def _one_box_per_cell(
    rows: list[Box], columns: list[Box], spans: list[Box], words: list[Word], cells: list[list[list[Word]]]
) -> list[Box]:
    """Return the spanning boxes with the model's duplicates left out: a box whose grid positions lie within another
    box's and which holds the same words is the same printed cell drawn twice; the box covering more positions stays
    (the first one when both cover the same). A box holding other words is another cell, whatever it overlaps."""
    covered = [set(_covered(span, rows, columns, cells)) for span in spans]
    held = [{id(w) for w in words_inside(words, span)} for span in spans]
    dropped = set()
    for k in range(len(spans)):
        for other in range(len(spans)):
            if k == other or other in dropped or not covered[k] or held[k] != held[other]:
                continue
            if covered[k] < covered[other] or (covered[k] == covered[other] and other < k):
                dropped.add(k)
                break
    return [span for k, span in enumerate(spans) if k not in dropped]


def _crossed_by_a_line(span: Box, rows: list[Box], rulings: Sequence[Box], seams: Sequence[Box]) -> bool:
    """Return True when visible horizontal lines cross a spanning box's whole width between two rows it covers.

    A line between two rows says they are two cells (Comptes nationaux p. 13: a code box drawn over its row and the
    section row below).
    """
    inner = [r for r in rows if _covered_share(span, (span[0], r[1], span[2], r[3])) > 0.5]
    return any(_ruled_across((above[3] + below[1]) / 2, span[0], span[2], rulings, seams)
               for above, below in zip(inner, inner[1:], strict=False))  # fmt: skip


def _ruled_across(y: float, x0: float, x1: float, rulings: Sequence[Box], seams: Sequence[Box]) -> bool:
    """Return True when visible horizontal lines within 3 points of ``y`` run from ``x0`` to ``x1``. A line may come
    in pieces, one per filled cell edge; a seam (two fills of one colour meeting) is not one a reader sees."""
    pieces = sorted(
        (max(rx0, x0), min(rx1, x1))
        for rx0, top, rx1, bottom in rulings
        if bottom - top <= 2 and abs((top + bottom) / 2 - y) <= 3 and rx1 > x0 and rx0 < x1
        and not any(abs((t + b) / 2 - (top + bottom) / 2) < 1 and sx0 <= rx0 + 1 and sx1 >= rx1 - 1
                    for sx0, t, sx1, b in seams)
    )  # fmt: skip
    reach = x0
    for start, end in pieces:
        if start > reach + 2:
            break
        reach = max(reach, end)
    return reach >= x1 - 2


_NUMBER = re.compile(r"[-+(]?\d[\d\s.,]*%?\)?\*?|[-–—]")  # a value: a number, or a dash for none


def _wrapped_rows(
    rows: list[Box], columns: list[Box], words: list[Word], rulings: Sequence[Box], seams: Sequence[Box]
) -> list[Box]:
    """Return the row boxes with a label wrapped inside one ruled row joined back (census p. 22: "Public
    administrations and Social / services provided to community", one line per model row, its share on the second).

    Only in a table that rules its rows: a rule between every two neighbouring rows of values. Two neighbouring rows
    are then one when a rule runs above the first and below the second and none between their words, and the first
    holds no value, the second does (a wrapped label prints its values on its last line), below the first row of
    values. A section heading ruled with its one row stays (no two rows of values ruled apart: energy and mines,
    Note de conjoncture p. 2); so does a row with no value under one (Maroc en chiffres p. 55: "including :
    Sardines"), and two rows of values under one rule (a table ruled by pairs).
    """
    if not rulings or len(rows) < 2 or not columns:
        return rows
    x0, x1 = min(c[0] for c in columns), max(c[2] for c in columns)
    bands = [(r[1], r[3]) for r in rows]
    numbered = [False] * len(rows)
    centres: list[list[float]] = [[] for _ in rows]  # word boxes run past their glyphs: their centres do not
    for w in words:
        k = _deepest(w.centre[1], bands)
        if k is not None and x0 <= w.centre[0] <= x1:
            numbered[k] = numbered[k] or bool(_NUMBER.fullmatch(w.text))
            centres[k].append(w.centre[1])
    middle = [(r[1] + r[3]) / 2 for r in rows]
    levels = sorted({(top + bottom) / 2 for rx0, top, rx1, bottom in rulings if bottom - top <= 2})

    def ruled(k: int) -> bool:  # a rule between the words of rows k - 1 and k (k == len(rows): below the last row)
        low = rows[0][1] - 3 if k == 0 else max(centres[k - 1], default=middle[k - 1])
        high = rows[-1][3] + 3 if k == len(rows) else min(centres[k], default=middle[k])
        return any(low <= y <= high and _ruled_across(y, x0, x1, rulings, seams) for y in levels)

    pairs = [k for k in range(1, len(rows)) if numbered[k - 1] and numbered[k]]
    if len(pairs) < 2 or not all(ruled(k) for k in pairs):
        return rows
    first = numbered.index(True)
    out: list[Box] = []
    k = 0
    while k < len(rows):
        joined = (
            k + 1 < len(rows) and k > first and not numbered[k] and numbered[k + 1]
            and ruled(k) and ruled(k + 2) and not ruled(k + 1)
        )  # fmt: skip
        if joined:
            upper, lower = rows[k], rows[k + 1]
            out.append((min(upper[0], lower[0]), upper[1], max(upper[2], lower[2]), lower[3]))
            k += 2
        else:
            out.append(rows[k])
            k += 1
    return out


def _rectangle(positions: list[tuple[int, int]], plan: list[tuple[int, tuple[float, float] | None]]) -> Merge | None:
    """Return the merged cell of grid positions (source rows) when they form a rectangle, in output rows."""
    sources = sorted({i for i, _ in positions})
    cols = sorted({j for _, j in positions})
    if len(positions) != len(sources) * len(cols) or sources != list(range(sources[0], sources[-1] + 1)):
        return None
    if cols != list(range(cols[0], cols[-1] + 1)):
        return None
    out_rows = [out for out, (source, _) in enumerate(plan) if source in sources]
    return Merge(out_rows[0], cols[0], len(out_rows), len(cols))


def grid_from_boxes(rows: list[Box], columns: list[Box], spans: list[Box], words: list[Word]) -> Grid:
    """Return the grid of row and column boxes (points) filled with the words whose centre each cell holds.

    A row holding two printed rows of values is cut in two (:func:`split_rows`); a spanning cell's text is repeated
    in every grid position it covers by half or more (see :func:`place_words`).
    """
    return place_words(rows, columns, spans, words).grid


_VALUE = re.compile(r"^[-+−–(]?\d[\d.,]*\)?%?\*?$|^[-–—]$")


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
