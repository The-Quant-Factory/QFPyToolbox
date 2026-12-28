"""The pages' elements put together as one document: units, reading order, ids, and tables kept whole over page
breaks. Values are never changed here: grids, titles and units are copied as printed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from qfpytoolbox.pdf.geometry import Box
from qfpytoolbox.pdf.grid import Grid, Merge

__all__ = ["Element", "assemble", "find_units"]

# Units as printed, in titles, header cells and the lines next to a table or chart. French, English and Arabic.
_UNIT_PATTERNS = [
    r"\(?\s*en\s+(?:milliers?|millions?|milliards?|mille)\s+(?:de\s+|d['’]\s*)?(?:dirhams?|dhs?|mad|euros?|dollars?|usd|tonnes?|habitants|personnes|logements|emplois)\b\s*\)?",
    r"\(?\s*en\s+(?:mdh|mmdh|kdh|mds?\s+(?:de\s+)?dh|mrds?\s+(?:de\s+)?dh|points?\s+de\s+pourcentage|pourcentage|%\s*du\s+pib|%|pb|dirhams?|dh|tonnes?)(?=[\s),.;:]|$)\s*\)?",
    r"\b(?:milliers?|millions?|milliards?)\s+de\s+(?:dirhams|dhs?|dh|mad|tonnes)\b",
    r"\b(?:MMDH|MDH|KDH|Mds?\s?DH|Mrds?\s?DH)\b",
    r"\(?\s*in\s+(?:thousands?|millions?|billions?)\s+of\s+(?:[A-Z][\w.]*\s+)?(?:dirhams|dollars|euros|units|tons|persons|people)\b\s*\)?",
    r"\(?\s*in\s+percent(?:age)?(?:\s+(?:points?\s+)?of\s+GDP)?\s*\)?",
    r"\b(?:percent|%)\s+of\s+GDP\b",
    r"\(\s*(?:USD|US\$|\$|€|EUR|MAD|DH)\s*(?:millions?|billions?|bn|mn|m)?\s*\)",
    r"\b(?:USD|US\$|EUR|MAD)\s+(?:millions?|billions?)\b",
    r"(?:ب)?(?:ملايين|مليون|ملايير|مليار|آلاف|ألف)\s+(?:ال)?(?:دراهم|درهم)",
    r"بالدرهم|بالمائة|بالمئة|بالنسبة\s+المئوية",
    r"\(\s*%\s*\)",
]
_UNITS = [re.compile(pattern, re.IGNORECASE) for pattern in _UNIT_PATTERNS]
_CONTINUED = re.compile(r"\b(?:suite|continued|cont\.|\(fin\)|end)\b|تابع|\(تتمة\)", re.IGNORECASE)
_NUMBER_CELL = re.compile(r"^[-+−]?\(?[\d\s.,]+\)?%?$")
_FURNITURE = frozenset({"page_header", "page_footer", "footnote"})
_LEVELS = ("low", "medium", "high")
_ID_LETTERS = {"table": "t", "table_of_contents": "t", "chart": "c", "picture": "f", "text": "x"}


@dataclass
class Element:
    """One element of a page (text block, table, chart, picture) with everything the output records about it."""

    element_type: str  # text, table, table_of_contents, chart, picture
    label: str  # the layout label (text, title, section_header...) or the picture's or chart's kind
    page: int
    box: Box | None
    text: str = ""
    words_from: str = "pdf_text"
    title: str = ""
    unit_line: str = ""
    grid: Grid = field(default_factory=list)
    header_rows: int = 0
    confidence: str | None = None
    reasons: list[str] = field(default_factory=list)
    in_review: bool = False
    element_id: str = ""
    last_page: int = 0
    units: str | None = None
    units_from: str | None = None
    merged: list[Merge] = field(default_factory=list)  # MYK-S6-22: the grid's merged cells


def find_units(text: str) -> str | None:
    """Return the first unit printed in a text, as printed (brackets dropped), None when there is none."""
    for pattern in _UNITS:
        match = pattern.search(text or "")
        if match:
            return match.group(0).strip().strip("()").strip()
    return None


def assemble(pages: list[tuple[int, float, list[Element]]]) -> list[Element]:
    """Return the document's elements in reading order, with ids and units; ``pages`` is ``(page, width, elements)``.

    A table continued over a page break becomes one element whose ``last_page`` is the page it ends on.
    """
    out: list[Element] = []
    for page, width, elements in pages:
        texts = [e for e in elements if e.element_type == "text" and e.box]
        counters: dict[str, int] = {}
        for element in elements:
            letter = _ID_LETTERS[element.element_type]
            counters[letter] = counters.get(letter, 0) + 1
            element.element_id, element.last_page = f"p{page}-{letter}{counters[letter]}", page
            if element.element_type in ("table", "table_of_contents", "chart"):
                _set_units(element, texts)
            if element.element_type == "table" and element.confidence == "low":
                element.in_review = True
        out += _reading_order(elements, width)
    return _keep_tables_whole(out)


def _near(blocks: list[Element], box: Box, above: float = 40, below: float = 30) -> tuple[list[Element], list[Element]]:
    """Return the text blocks just above (within ``above`` points) and just below a box, overlapping it horizontally."""
    found_above, found_below = [], []
    for block in blocks:
        x0, y0, x1, y1 = block.box
        if min(x1, box[2]) - max(x0, box[0]) <= 0:
            continue
        if -2 <= box[1] - y1 <= above:
            found_above.append(block)
        elif -2 <= y0 - box[3] <= below:
            found_below.append(block)
    return found_above, found_below


def _set_units(element: Element, blocks: list[Element]) -> None:
    """Find a table's or chart's units: its unit line, title, the lines above, its header, its text, the lines below."""
    above, below = _near(blocks, element.box)
    header = " ".join(cell for row in element.grid[: element.header_rows] for cell in row)
    inside = element.text if element.element_type == "chart" else ""
    candidates = [("unit_line", element.unit_line), ("title", element.title)]
    candidates += [("above", block.text) for block in above] + [("header", header), ("inside", inside)]
    candidates += [("below", block.text) for block in below]
    for where, text in candidates:
        unit = find_units(text)
        if unit:
            element.units, element.units_from = unit, where
            return


def _reading_order(elements: list[Element], width: float) -> list[Element]:
    """Return a page's elements top to bottom, side-by-side columns left first, page headers first and footers last.

    Elements narrower than 55% of the page that sit in one half form columns until a full-width element breaks them.
    """
    placed = [e for e in elements if e.box]
    loose = [e for e in elements if not e.box]
    order: list[Element] = []
    band: list[Element] = []
    for element in sorted(placed, key=lambda e: (e.box[1], e.box[0])):
        x0, _, x1, _ = element.box
        if (x1 - x0) < 0.55 * width and (x1 <= width / 2 + 10 or x0 >= width / 2 - 10):
            band.append(element)
            continue
        order += sorted(band, key=lambda e: (e.box[0] >= width / 2, e.box[1], e.box[0]))
        band = []
        order.append(element)
    order += sorted(band, key=lambda e: (e.box[0] >= width / 2, e.box[1], e.box[0]))
    heads = [e for e in order if e.label == "page_header"]
    tails = [e for e in order if e.label in ("page_footer", "footnote")]
    body = [e for e in order if e not in heads and e not in tails]
    return heads + body + loose + tails


def _drop_empty_columns(grid: Grid) -> Grid:
    """Return the grid without its empty columns."""
    return _without_columns(grid, _kept_columns(grid))


def _kept_columns(grid: Grid) -> list[int]:
    """Return the columns of a grid holding some text."""
    return [j for j in range(len(grid[0])) if any(j < len(row) and row[j].strip() for row in grid)] if grid else []


def _without_columns(grid: Grid, keep: list[int]) -> Grid:
    """Return the grid with only the columns ``keep``."""
    return [[row[j] if j < len(row) else "" for j in keep] for row in grid]


def _kept_merges(merged: list[Merge], keep: list[int]) -> list[Merge]:
    """Return merged cells renumbered for the columns ``keep`` (MYK-S6-22); one left covering one position goes."""
    index = {old: new for new, old in enumerate(keep)}
    out = []
    for merge in merged:
        cols = [index[j] for j in range(merge.col, merge.col + merge.col_span) if j in index]
        if cols and merge.row_span * len(cols) > 1:
            out.append(Merge(merge.row, cols[0], merge.row_span, len(cols)))
    return out


def _same_header(first: Grid, second: Grid, rows: int) -> bool:
    """Return True when the next page prints the header again: 85% of its cells equal."""
    if rows <= 0 or len(first) < rows or len(second) < rows:
        return False
    pairs = [
        (a.strip(), b.strip())
        for row_a, row_b in zip(first[:rows], second[:rows], strict=False)
        for a, b in zip(row_a, row_b, strict=False)
    ]
    return bool(pairs) and sum(a == b for a, b in pairs) >= 0.85 * len(pairs)


def _continues(first: Element, second: Element, running: set[str]) -> bool:
    """Return True when ``second`` (top of the next page) carries on ``first`` (bottom of its page).

    Same columns (empty ones aside), a repeated header or none, and no title of its own (one saying it continues,
    or the page's running title, does not count).
    """
    keep_a, keep_b = _kept_columns(first.grid), _kept_columns(second.grid)
    grid_a, grid_b = _without_columns(first.grid, keep_a), _without_columns(second.grid, keep_b)
    if not grid_a or not grid_b or len(grid_a[0]) != len(grid_b[0]):
        return False
    title = second.title.strip()
    if title and title != first.title.strip() and not _CONTINUED.search(title):
        if not any(SequenceMatcher(None, title, other).ratio() >= 0.9 for other in running):
            return False
    first.grid, second.grid = grid_a, grid_b
    first.merged, second.merged = _kept_merges(first.merged, keep_a), _kept_merges(second.merged, keep_b)
    starts_with_values = any(_NUMBER_CELL.match(cell.strip()) and cell.strip() for cell in grid_b[0][1:])
    return _same_header(grid_a, grid_b, first.header_rows) or starts_with_values


def _merge(first: Element, second: Element) -> None:
    """Append ``second``'s rows (its repeated header dropped) to ``first`` and combine their confidence."""
    rows = first.header_rows if _same_header(first.grid, second.grid, first.header_rows) else 0
    offset = len(first.grid) - rows
    first.merged = first.merged + [Merge(m.row + offset, m.col, m.row_span, m.col_span)
                                   for m in second.merged if m.row >= rows]  # fmt: skip
    first.grid = first.grid + second.grid[rows:]
    first.text = grid_text(first.grid)
    first.last_page = second.last_page
    if first.confidence and second.confidence:
        first.confidence = min(first.confidence, second.confidence, key=_LEVELS.index)
    first.reasons = first.reasons + [f"p. {second.page}: {reason}" for reason in second.reasons]
    first.in_review = first.in_review or second.in_review


def grid_text(grid: Grid) -> str:
    """Return a grid as text: one line per row, cells separated by `` | ``."""
    return "\n".join(" | ".join(row) for row in grid)


def _keep_tables_whole(elements: list[Element]) -> list[Element]:
    """Join a table running over a page break: the last table of a page (only furniture after it) and the first
    table of the next page (only furniture before it)."""
    texts: dict[int, set[str]] = {}
    for element in elements:
        if element.element_type == "text":
            texts.setdefault(element.page, set()).add(element.text.strip())

    def furniture(element: Element) -> bool:
        """Return True for page headers and footers, a running title, and fragments without letters."""
        if element.element_type != "text":
            return False
        text = element.text.strip()
        if element.label in _FURNITURE or sum(ch.isalpha() for ch in text) < 3:
            return True
        nearby = texts.get(element.page - 1, set()) | texts.get(element.page + 1, set())
        return any(SequenceMatcher(None, text, other).ratio() >= 0.9
                   for other in nearby if abs(len(other) - len(text)) < 0.2 * len(text) + 5)  # fmt: skip

    out: list[Element] = []
    for element in elements:
        if element.element_type == "table" and out:
            k = len(out) - 1
            while k >= 0 and furniture(out[k]):
                k -= 1
            previous = out[k] if k >= 0 else None
            first_on_page = all(furniture(other) for other in out[k + 1 :])
            if (previous is not None and previous.element_type == "table" and previous.last_page == element.page - 1
                    and first_on_page and _continues(previous, element, texts.get(element.page - 1, set()))):  # fmt: skip
                _merge(previous, element)
                continue
        out.append(element)
    return out
