"""Check a table's header structure against the page, and fix it where the page is clear.

A structure model can merge header cells the page keeps apart (``Proj.`` stretched over every year) or repeat a
column. The page has its own evidence, independent of any model:

- ruling lines: the line under a merged header covers exactly the columns it heads; a vertical line inside a merged
  header means it is not merged there;
- header words: a merged header's text sits over its columns, centred or aligned to one side.

:func:`check_header` returns the grid with the clear cases fixed and how much of the header the page confirms.
Coordinates are points in the upright table's frame (:func:`~qfpytoolbox.pdf.orientation.upright_table`).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from qfpytoolbox.pdf.geometry import Box, join_words, text_tokens
from qfpytoolbox.pdf.grid import Grid
from qfpytoolbox.pdf.refill import Cell, page_phrases, refill
from qfpytoolbox.pdf.words import Word

__all__ = [
    "HeaderCheck",
    "check_header",
    "drawn_lines",
    "stacked_tables",
    "fill_seams",
    "find_sections",
    "header_rows",
    "image_rulings",
    "ruling_segments",
]

_NUMBER = re.compile(r"^\*?[-+−]?\(?\d+(?:[.,  ]\d+)*\)?\s*%?$")
_YEAR = re.compile(r"^\*{0,2}(19|20)\d\d\*{0,2}$")  # "*2026": a provisional year


@dataclass
class HeaderCheck:
    """A grid with the clear header cases fixed, and how many merged header cells the page confirms or contradicts."""

    grid: Grid
    agree: int = 0
    disagree: int = 0
    fixed: int = 0
    issues: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        """Return the counts and issues as plain data."""
        return {"agree": self.agree, "disagree": self.disagree, "fixed": self.fixed, "issues": list(self.issues)}


@dataclass
class _Frame:
    """A table placed on the page: column and row edges (on the box), body column centres, ruling lines, words."""

    x_edges: list[float]
    y_edges: list[float]
    centres: list[float]
    horizontal: list[list[float]]
    vertical: list[list[float]]
    words: list[Word]
    seams: list[list[float]] = field(default_factory=list)  # vertical lines that are fill seams, as ``vertical``


def header_rows(grid: Grid) -> int:
    """Return the number of leading rows holding no number other than years."""
    count = 0
    for row in grid:
        if any(_NUMBER.match(c.strip()) and not _YEAR.match(c.strip()) for c in row if c.strip()):
            break
        count += 1
    return count


def ruling_segments(path: str, page_number: int) -> list[Box]:
    """Return the thin lines drawn on a page as boxes in points: lines, thin rectangles, and the edges of filled cell
    backgrounds (a header drawn as coloured blocks)."""
    return drawn_lines(path, page_number)[0]


def drawn_lines(path: str, page_number: int) -> tuple[list[Box], list[Box], list[dict]]:
    """Return a page's ruling lines (:func:`ruling_segments`), among them the fill seams (:func:`fill_seams`), and
    its fills (filled rectangles and bands, :func:`lines_and_seams`) as pdfplumber rectangles."""
    import pdfplumber  # noqa: PLC0415

    with pdfplumber.open(path) as pdf:
        page = pdf.pages[page_number - 1]
        lines, seams = lines_and_seams(page.lines, page.rects)
        fills = [r for r in [*page.rects, *_bands(page.lines)] if _is_fill(r)]
        return lines, seams, fills


def _is_fill(rect: dict) -> bool:
    """Return True for a filled rectangle with no stroke, 2 points thick or more, of a known colour."""
    return (not rect.get("stroke") and rect.get("fill", True) and min(rect["width"], rect["height"]) >= 2
            and rect.get("non_stroking_color") is not None)  # fmt: skip


def _bands(lines: Sequence[dict]) -> list[dict]:
    """Return the strokes 2 points wide or more as filled rectangles (pdfplumber gives a stroke's points only)."""
    out = []
    for line in lines:
        width = line.get("linewidth") or 0.0
        if width < 2:
            continue
        half = width / 2
        if line["x1"] - line["x0"] >= line["bottom"] - line["top"]:  # horizontal
            middle = (line["top"] + line["bottom"]) / 2
            x0, top, x1, bottom = line["x0"], middle - half, line["x1"], middle + half
        else:
            middle = (line["x0"] + line["x1"]) / 2
            x0, top, x1, bottom = middle - half, line["top"], middle + half, line["bottom"]
        out.append({"x0": x0, "x1": x1, "top": top, "bottom": bottom, "width": x1 - x0, "height": bottom - top,
                    "stroke": False, "fill": True, "non_stroking_color": line.get("stroking_color")})  # fmt: skip
    return out


def stacked_tables(box: Box, words: Sequence[Word], fills: Sequence[dict]) -> list[Box]:
    """Return a table box cut where another table starts under it, or the box alone.

    A table's header often sits on a band of colour. A second band of that colour lower in the table, holding words,
    with at least two lines of values above it since the band before, is the next table's header (Repères p. 2: the
    funds under the stock market, one table to the model). The first band must be the table's top (no word above it);
    bands with fewer than two lines of values between them are shaded rows, not headers. ``fills`` are pdfplumber
    rectangles (:func:`drawn_lines`).
    """
    x0, top, x1, bottom = box
    inside = [w for w in words if x0 <= w.centre[0] <= x1 and top <= w.centre[1] <= bottom]
    if not inside:
        return [box]
    first_word = min(w.centre[1] for w in inside)
    value_lines = _line_centres([w for w in inside if any(c.isdigit() for c in w.text)])
    by_colour: dict[tuple, list[dict]] = {}
    for rect in fills:
        if _is_fill(rect) and rect["x0"] < x1 and rect["x1"] > x0 and rect["top"] < bottom and rect["bottom"] > top:
            by_colour.setdefault(_colour(rect["non_stroking_color"]), []).append(rect)
    for rects in by_colour.values():
        bands = [b for b in _vertical_bands(rects) if b[3] - b[2] >= 0.5 * (x1 - x0)]
        if len(bands) < 2 or first_word < bands[0][0]:
            continue
        cuts = []
        for previous, band in zip(bands, bands[1:], strict=False):
            between = [y for y in value_lines if previous[1] <= y <= band[0]]
            holds_words = any(band[0] <= w.centre[1] <= band[1] for w in inside)
            if len(between) < 2 or not holds_words:
                cuts = []
                break
            cuts.append(round(band[0], 1))
        if cuts:
            edges = [top, *cuts, bottom]
            return [(x0, a, x1, b) for a, b in zip(edges, edges[1:], strict=False)]
    return [box]


def _vertical_bands(rects: Sequence[dict]) -> list[tuple[float, float, float, float]]:
    """Return fills joined where they touch or overlap top to bottom, as (top, bottom, x0, x1), top first."""
    bands: list[list[float]] = []
    for rect in sorted(rects, key=lambda r: r["top"]):
        if bands and rect["top"] <= bands[-1][1] + 1:
            band = bands[-1]
            band[1] = max(band[1], rect["bottom"])
            band[2], band[3] = min(band[2], rect["x0"]), max(band[3], rect["x1"])
        else:
            bands.append([rect["top"], rect["bottom"], rect["x0"], rect["x1"]])
    return [tuple(b) for b in bands]


def _line_centres(words: Sequence[Word]) -> list[float]:
    """Return the vertical centres of the lines some words make (a word within half a height of a line is on it)."""
    centres: list[float] = []
    for word in sorted(words, key=lambda w: w.centre[1]):
        if not centres or word.centre[1] - centres[-1] > 0.5 * word.height:
            centres.append(word.centre[1])
    return centres


def lines_and_seams(lines: Sequence[dict], rects: Sequence[dict]) -> tuple[list[Box], list[Box]]:
    """Return the ruling lines and fill seams of a page's pdfplumber ``lines`` and ``rects``.

    A thin line is a line. A rectangle 2 points thick or more gives its four edges. So does a stroke 2 points wide or
    more: it is a band, and pdfplumber gives its points, not its width (Maroc en chiffres p. 90: grey bands drawn as
    11-point strokes came out as lines through the middle of their text).
    """
    out: list[Box] = []
    thin = [line for line in lines if (line.get("linewidth") or 0.0) < 2]
    out += [(line["x0"], line["top"], line["x1"], line["bottom"]) for line in thin]
    bands = _bands(lines)
    for rect in [*rects, *bands]:
        x0, top, x1, bottom = rect["x0"], rect["top"], rect["x1"], rect["bottom"]
        if min(rect["width"], rect["height"]) < 2:
            out.append((x0, top, x1, bottom))
        else:
            out += [(x0, top, x1, top), (x0, bottom, x1, bottom), (x0, top, x0, bottom), (x1, top, x1, bottom)]
    return out, fill_seams([*rects, *bands], thin)


def fill_seams(rects: Sequence[dict], lines: Sequence[dict] = ()) -> list[Box]:
    """Return where two filled rectangles of one colour touch, as lines in points: vertical where they sit side by
    side, horizontal where one sits on the other.

    ruling_segments gives every filled rectangle's edges as lines; where a same-coloured fill continues on the other
    side, no line shows on the page (a header band drawn as several blocks). Rectangles with a stroke, thin ones and
    places a drawn line covers are left out. ``rects`` and ``lines`` are pdfplumber objects.
    """
    fills = [r for r in rects if not r.get("stroke") and r.get("fill", True) and min(r["width"], r["height"]) >= 2
             and r.get("non_stroking_color") is not None]  # fmt: skip
    drawn = list(lines) + [r for r in rects if r.get("stroke") or min(r["width"], r["height"]) < 2]
    seams: list[Box] = []
    for first in fills:
        for second in fills:
            if first is second or _colour(first["non_stroking_color"]) != _colour(second["non_stroking_color"]):
                continue
            if abs(first["x1"] - second["x0"]) <= 0.5:  # side by side
                x, top, bottom = (
                    (first["x1"] + second["x0"]) / 2,
                    max(first["top"], second["top"]),
                    min(first["bottom"], second["bottom"]),
                )
                if bottom - top >= 1 and not any(
                    abs(d["x1"] - d["x0"]) < 2
                    and d["x0"] - 1 <= x <= d["x1"] + 1
                    and d["top"] < bottom
                    and d["bottom"] > top
                    for d in drawn
                ):
                    seams.append((x, top, x, bottom))
            if abs(first["bottom"] - second["top"]) <= 0.5:  # one on the other
                y, left, right = (
                    (first["bottom"] + second["top"]) / 2,
                    max(first["x0"], second["x0"]),
                    min(first["x1"], second["x1"]),
                )
                if right - left >= 1 and not any(
                    abs(d["bottom"] - d["top"]) < 2
                    and d["top"] - 1 <= y <= d["bottom"] + 1
                    and d["x0"] < right
                    and d["x1"] > left
                    for d in drawn
                ):
                    seams.append((left, y, right, y))
    return seams  # fmt: skip


def _colour(value) -> tuple:
    """Return a fill colour as a tuple: pdfplumber gives a grey as one number, other colours as a list or tuple."""
    return tuple(value) if isinstance(value, (list, tuple)) else (value,)


def image_rulings(image, scale: float, origin: tuple[float, float] = (0.0, 0.0), min_length: float = 18.0) -> list[Box]:
    """Return the ruling lines of a picture (a table pasted as an image has no vector lines), as boxes in points.

    Rules are runs of dark pixels at least ``min_length`` points long and at most 3 points thick; text strokes are
    shorter. ``image`` is rendered at ``scale`` pixels per point and its top-left corner is ``origin`` on the page.
    """
    import numpy  # noqa: PLC0415

    dark = numpy.asarray(image.convert("L"), dtype=numpy.uint8) < 200  # rules are often light grey
    need, thick = int(min_length * scale), max(2, int(3 * scale))
    out = []
    for axis in (0, 1):  # 0: horizontal rules (runs along each pixel row), 1: vertical
        for first, last, start, end in _pixel_rules(dark if axis == 0 else dark.T, need, thick):
            if axis == 0:
                out.append((origin[0] + start / scale, origin[1] + first / scale,
                            origin[0] + end / scale, origin[1] + (last + 1) / scale))  # fmt: skip
            else:
                out.append((origin[0] + first / scale, origin[1] + start / scale,
                            origin[0] + (last + 1) / scale, origin[1] + end / scale))  # fmt: skip
    return out


def _pixel_rules(plane, need: int, thick: int) -> list[list[int]]:
    """Return the rules of a boolean image along its rows as ``[first row, last row, start, end]``.

    Neighbouring rows with overlapping runs are one rule, unless it grows thicker than ``thick`` (a filled block).
    """
    import numpy  # noqa: PLC0415

    groups: list[list[int]] = []
    for index, row in enumerate(plane):
        changes = numpy.flatnonzero(numpy.diff(numpy.concatenate(([0], row.astype(numpy.int8), [0]))))
        for start, end in zip(changes[::2], changes[1::2], strict=False):
            if end - start < need:
                continue
            for group in groups:
                if group[1] == index - 1 and min(end, group[3]) - max(start, group[2]) > 0.5 * (end - start):
                    group[1], group[2], group[3] = index, min(start, group[2]), max(end, group[3])
                    break
            else:
                groups.append([index, index, int(start), int(end)])
    return [group for group in groups if group[1] - group[0] + 1 <= thick]


def _cells_of(grid: Grid) -> list[Cell]:
    """Return a grid as structure cells: equal neighbouring labels form one merged cell, numbers stay separate."""
    top = header_rows(grid)
    taken, cells = set(), []
    for i, row in enumerate(grid):
        for j, text in enumerate(row):
            if (i, j) in taken:
                continue
            label = bool(text) and (i < top or not _NUMBER.match(text.strip()))
            colspan = 1
            while label and j + colspan < len(row) and row[j + colspan] == text:
                colspan += 1
            rowspan = 1
            while label and i + rowspan < len(grid) and all(grid[i + rowspan][j + d] == text for d in range(colspan)):
                rowspan += 1
            taken.update((i + di, j + dj) for di in range(rowspan) for dj in range(colspan))
            cells.append(Cell(i, j, rowspan, colspan, text))
    return cells


def _drop_doubled_columns(grid: Grid) -> tuple[Grid, list[str]]:
    """Merge every column that repeats its left neighbour in every row; return the grid and one issue per merge."""
    issues = []
    j = 1
    while grid and j < len(grid[0]):
        if any(row[j] for row in grid) and all(row[j] == row[j - 1] for row in grid):
            grid = [row[:j] + row[j + 1 :] for row in grid]
            issues.append(f"column {j} repeated column {j - 1} in every row: merged")
        else:
            j += 1
    return grid, issues


def _joined_lines(segments: Sequence[Box], axis: int) -> list[list[float]]:
    """Return horizontal (axis 0) or vertical (axis 1) lines as ``[start, end, at]``, collinear touching ones joined."""
    lines = []
    for x0, top, x1, bottom in segments:
        if axis == 0 and x1 - x0 > 3 * max(bottom - top, 0.1) and bottom - top < 2:
            lines.append([x0, x1, (top + bottom) / 2])
        elif axis == 1 and bottom - top > 3 * max(x1 - x0, 0.1) and x1 - x0 < 2:
            lines.append([top, bottom, (x0 + x1) / 2])
    lines.sort(key=lambda line: (round(line[2]), line[0]))
    out: list[list[float]] = []
    for line in lines:
        if out and abs(out[-1][2] - line[2]) < 1 and line[0] <= out[-1][1] + 2:
            out[-1][1] = max(out[-1][1], line[1])
        else:
            out.append(line)
    return out


def _frame(
    grid: Grid, words: list[Word], box: Box, rulings: Sequence[Box], top: int, seams: Sequence[Box] = ()
) -> _Frame | None:
    """Return the table placed on the page, None when its rows and columns cannot be placed."""
    _, report = refill(_cells_of(grid), words, box)
    if not report.x_edges or not report.y_edges:
        return None
    x_edges = [max(box[0], min(box[2], x)) for x in report.x_edges]  # refill puts the outer edges beyond the box
    y_edges = [max(box[1], min(box[3], y)) for y in report.y_edges]
    centres = []  # a column sits where its body words are (median centre)
    for j in range(len(x_edges) - 1):
        xs = sorted(w.centre[0] for w in words if x_edges[j] <= w.centre[0] < x_edges[j + 1]
                    and y_edges[top] <= w.centre[1] <= box[3])  # fmt: skip
        centres.append(xs[len(xs) // 2] if xs else (x_edges[j] + x_edges[j + 1]) / 2)
    width = box[2] - box[0]
    horizontal = [
        line for line in _joined_lines(rulings, 0) if line[1] - line[0] < 0.9 * width
    ]  # full width heads nothing
    return _Frame(x_edges, y_edges, centres, horizontal, _joined_lines(rulings, 1), words, _joined_lines(seams, 1))


def check_header(
    grid: Grid, words: list[Word], box: Box, rulings: Sequence[Box] = (), seams: Sequence[Box] = ()
) -> HeaderCheck:
    """Return a refilled grid's header checked against the page's words and ruling lines, clear cases fixed.

    ``seams`` are the rulings no reader sees (:func:`fill_seams`)."""
    grid, issues = _drop_doubled_columns([list(row) for row in grid])
    result = HeaderCheck(grid, disagree=len(issues), fixed=len(issues), issues=issues)
    if not grid or not grid[0]:
        return result
    top = header_rows(grid)
    if not top or top == len(grid):
        return result
    frame = _frame(grid, words, box, rulings, top, seams)
    if frame is None:
        return result
    for block in _merged_blocks(grid, top):
        _check_block(result, frame, block)
    return result


def _merged_blocks(grid: Grid, top: int) -> list[tuple[int, int, int, int, str]]:
    """Return the merged header blocks as ``(first row, last row, first col, last col, text)``."""
    blocks, done = [], set()
    for i in range(top):
        j = 0
        while j < len(grid[i]):
            text, a = grid[i][j], j
            while j + 1 < len(grid[i]) and grid[i][j + 1] == text:
                j += 1
            b, j = j, j + 1
            if not text or a == b or (i, a, b) in done:
                continue
            last = i
            while last + 1 < top and all(grid[last + 1][c] == text for c in range(a, b + 1)):
                last += 1
            done.update((r, a, b) for r in range(i, last + 1))
            blocks.append((i, last, a, b, text))
    return blocks


def _check_block(result: HeaderCheck, frame: _Frame, block: tuple[int, int, int, int, str]) -> None:
    """Check one merged header block: ruling lines first, then where its words sit; fix it when the page is clear."""
    i, last, a, b, text = block
    grid, xe, ye = result.grid, frame.x_edges, frame.y_edges
    tokens = set(text_tokens(text))
    own = [w for w in frame.words if ye[i] <= w.centre[1] < ye[last + 1] and xe[a] <= w.centre[0] < xe[b + 1]
           and set(text_tokens(w.text)) & tokens]  # fmt: skip
    if not own:
        return
    expected = _ruling_span(grid, frame, block, own)
    if expected is not None and _leaves_a_value_column_bare(grid, frame, block, expected):
        expected = None  # a cell border the drawing keeps inside a group header, not the header's border
    if expected is not None:
        if expected == (a, b):
            result.agree += 1
            return
        result.disagree += 1
        result.fixed += 1
        result.issues.append(f'row {i} "{text}" spans columns {a}-{b}; the ruling says {expected[0]}-{expected[1]}')
        _respan(grid, frame, block, expected)
        return
    left, right = min(w.x0 for w in own), max(w.x1 for w in own)
    span = xe[b + 1] - xe[a]
    centred = abs((left + right) / 2 - (xe[a] + xe[b + 1]) / 2) <= 0.25 * span
    if not centred and a == 0 and xe[0] - 1 <= left and right <= xe[1] + 1:
        # A row label inside the label column, not centred over the span, heads no value column.
        result.disagree += 1
        result.fixed += 1
        result.issues.append(f'row {i} "{text}" spans columns {a}-{b} but is printed inside column 0')
        _respan(grid, frame, block, (0, 0))
        return
    if centred or left - xe[a] <= 0.15 * span or xe[b + 1] - right <= 0.15 * span:
        result.agree += 1
    else:
        result.disagree += 1
        result.issues.append(f'row {i} "{text}" spans columns {a}-{b} but its text sits off its centre')


def _ruling_span(grid: Grid, frame: _Frame, block: tuple, own: list[Word]) -> tuple[int, int] | None:
    """Return the columns the ruling lines give a header block, None when they say nothing.

    1. The line just under its text, at least as wide, not running under a neighbouring header with other text.
    2. A vertical line crossing the header's band between two of its columns splits it.
    """
    i, last, a, b, text = block
    xe, ye, centres = frame.x_edges, frame.y_edges, frame.centres
    left, right = min(w.x0 for w in own), max(w.x1 for w in own)
    middle, base, height = (left + right) / 2, max(w.bottom for w in own), max(w.height for w in own)
    below = [
        s for s in frame.horizontal if base - 1 <= s[2] <= base + height and s[0] <= left + 2 and s[1] >= right - 2
    ]
    if below:
        line = min(below, key=lambda s: s[2])
        cols = [c for c, x in enumerate(centres) if line[0] - 1 <= x <= line[1] + 1]
        others = [c for c in cols if not a <= c <= b and grid[i][c] and grid[i][c] != text]
        if cols and not others:
            return cols[0], cols[-1]
    cuts = [s[2] for s in frame.vertical
            if s[0] <= ye[i] + 2 and s[1] >= ye[last + 1] - 2 and centres[a] < s[2] < centres[b]]  # fmt: skip
    if cuts:
        cut_left = max([x for x in cuts if x < middle], default=xe[a])
        cut_right = min([x for x in cuts if x > middle], default=xe[b + 1])
        cols = [c for c in range(a, b + 1) if cut_left <= centres[c] <= cut_right]
        if cols:
            return cols[0], cols[-1]
    return None


def _leaves_a_value_column_bare(grid: Grid, frame: _Frame, block: tuple, expected: tuple[int, int]) -> bool:
    """Return True when moving a header block to ``expected`` takes it off a value column with no visible line
    between them and nothing else printed over it in the block's band: that column would head nothing.

    A group header is often drawn as several fills of one colour that meet inside it; the meeting edge comes as a
    vertical line no reader sees (a seam), and the header still heads every column under it. A visible line (a box
    edge with no fill beyond it) is a border. A label column (row labels, not values) may be left: a period header
    stretched over it by the model is fixed by that line.
    """
    i, last, a, b, _ = block
    xe, ye, centres, top = frame.x_edges, frame.y_edges, frame.centres, header_rows(grid)
    for c in range(a, b + 1):
        if expected[0] <= c <= expected[1]:
            continue
        body = [row[c].strip() for row in grid[top:] if c < len(row) and row[c].strip()]
        if not body or sum(bool(_NUMBER.match(text)) for text in body) * 2 <= len(body):
            continue
        if [w for w in frame.words if ye[i] <= w.centre[1] < ye[last + 1] and xe[c] <= w.centre[0] < xe[c + 1]]:
            continue
        kept = expected[0] if c < expected[0] else expected[1]
        low, high = sorted((centres[c], centres[kept]))
        visible = [line for line in frame.vertical if low < line[2] < high and line[0] <= ye[i] + 2
                   and line[1] >= ye[last + 1] - 2 and not _is_seam(line, frame.seams)]  # fmt: skip
        if not visible:
            return True
    return False


def _is_seam(line: list[float], seams: list[list[float]]) -> bool:
    """Return True when a vertical ruling line lies along fill seams over its whole length."""
    return any(abs(seam[2] - line[2]) < 1 and seam[0] <= line[0] + 1 and seam[1] >= line[1] - 1 for seam in seams)


def _respan(grid: Grid, frame: _Frame, block: tuple, expected: tuple[int, int]) -> None:
    """Rewrite a merged header block over the columns the page gives it.

    Columns it leaves get the header phrases printed over them in that band; columns it gains must have been empty.
    The text kept over the new span is the block's own words printed there.
    """
    i, last, a, b, text = block
    xe, ye = frame.x_edges, frame.y_edges
    first_col, last_col = expected
    left = [c for c in range(a, b + 1) if c < first_col]
    right = [c for c in range(a, b + 1) if c > last_col]
    for r in range(i, last + 1):
        for c in range(min(a, first_col), max(b, last_col) + 1):
            if first_col <= c <= last_col and (a <= c <= b or not grid[r][c]):
                grid[r][c] = text
        for part in (left, right):
            if part:
                _refill_columns(grid, frame, r, part)
    tokens = set(text_tokens(text))
    inside = [w for w in frame.words if ye[i] <= w.centre[1] < ye[last + 1] and xe[first_col] <= w.centre[0] < xe[last_col + 1]
              and set(text_tokens(w.text)) & tokens]  # fmt: skip
    if inside:
        kept = join_words(inside)
        for r in range(i, last + 1):
            for c in range(first_col, last_col + 1):
                grid[r][c] = kept


def _refill_columns(grid: Grid, frame: _Frame, row: int, columns: list[int]) -> None:
    """Fill a header row's columns with the phrases printed over each; a phrase across several is their shared header."""
    xe, ye = frame.x_edges, frame.y_edges
    mine = [
        w
        for w in frame.words
        if ye[row] <= w.centre[1] < ye[row + 1] and xe[columns[0]] <= w.centre[0] < xe[columns[-1] + 1]
    ]
    pieces: dict[int, list[Word]] = {c: [] for c in columns}
    for phrase in page_phrases(mine):
        for c in columns:
            if xe[c] < phrase.x1 and xe[c + 1] > phrase.x0:
                pieces[c] += phrase.words
    for c in columns:
        grid[row][c] = join_words(pieces[c])


_TICK = re.compile(r"^[xX×✓✔☑]$")


def _is_value(text: str) -> bool:
    """Return True for a cell holding a value: a number or a tick."""
    text = str(text or "").strip()
    return bool(text) and (bool(_TICK.match(text)) or any(ch.isdigit() for ch in text) and not _has_letters(text))


def _has_letters(text: str) -> bool:
    """Return True when a text holds letters."""
    return any(ch.isalpha() for ch in text)


def find_sections(grid: list[list[str]], merged: list, header_rows: int) -> tuple[list[bool], list[int]]:
    """MYK-S6-22: each row's header flag and section, the row where the header block above it starts.

    The top ``header_rows`` rows are a header. Further down, a row holding no value (number or tick) is a header row
    when it repeats a top header row in the value columns (a form printing its column names again before each
    section), or is one merged cell across the table (a section title). A header block goes on while the next row
    holds no value and has text in the value columns (its column names under a section title).
    """
    count = len(grid)
    is_header = [i < header_rows for i in range(count)]
    width = max((len(row) for row in grid), default=0)
    value_columns = {j for row in grid[header_rows:] for j, cell in enumerate(row) if _is_value(cell)}
    top = [[str(c).strip() for c in row] for row in grid[:header_rows]]
    across = {m.row for m in merged if m.col == 0 and m.col_span >= width}
    for i in range(header_rows, count):
        row = [str(c).strip() for c in grid[i]]
        if any(_is_value(cell) for cell in row):
            continue
        repeats = bool(value_columns) and any(
            all(j < len(t) and j < len(row) and row[j] == t[j] for j in value_columns)
            and any(row[j] for j in value_columns if j < len(row))
            for t in top
        )
        follows = (i > 0 and is_header[i - 1] and bool(value_columns)
                   and all(j < len(row) and row[j] and not _is_value(row[j]) for j in value_columns))  # fmt: skip
        if repeats or i in across or follows:
            is_header[i] = True
    section, start = [], 0
    for i in range(count):
        if is_header[i] and (i == 0 or not is_header[i - 1]):
            start = i
        section.append(start)
    return is_header, section
