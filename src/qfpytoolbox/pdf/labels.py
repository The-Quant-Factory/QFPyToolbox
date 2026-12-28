"""Row labels printed over several lines, put back on the row their values are on.

A label wrapped over two or three lines has lines outside its values' band, which the structure puts in the
neighbouring row: every value of both rows is then under a wrong label. Only which row each label word belongs to
changes here; values are never touched. From the page's geometry, for the label column:

1. each row holding values is found on the page by its numbers;
2. the label column's words are grouped into printed lines;
3. a line crossing a row's value band belongs to that row;
4. a line between two rows goes to one of them: a ruling line between it and the other row decides, else a hanging
   indent, else the line gaps (a label's own lines are closer together than two rows are). When nothing decides,
   both rows keep the structure's labels and the table is flagged.

The checks reported for the confidence: one label per value row, no fragment left as a row, every label line used.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from qfpytoolbox.pdf.geometry import Box, join_words, text_tokens, words_inside
from qfpytoolbox.pdf.grid import Grid
from qfpytoolbox.pdf.header_check import header_rows
from qfpytoolbox.pdf.refill import Phrase, page_phrases
from qfpytoolbox.pdf.words import Word

__all__ = ["LabelReport", "regroup_labels"]

_NUMBER = re.compile(r"^[-+−–]?\(?[\d][\d\s.,]*\)?%?\*?$")


@dataclass
class LabelReport:
    """What the regrouping changed and why a table's labels may not be trusted (``reasons``, empty when fine)."""

    changed_rows: int = 0
    removed_rows: int = 0
    ambiguous: int = 0
    checks: dict[str, bool] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when no check failed."""
        return not self.reasons


@dataclass
class _Line:
    """A printed line of the label column."""

    words: list[Word]
    middle: float
    top: float
    bottom: float

    @property
    def text(self) -> str:
        """The line's text."""
        return join_words(self.words)


@dataclass
class _Table:
    """What the regrouping knows of one table: its label column, value rows on the page and label lines."""

    grid: Grid
    header: int
    label: int
    anchors: dict[int, tuple[float, float]]  # value row -> its band (top, bottom) on the page
    lines: list[_Line]
    rtl: bool
    x0: float
    x1: float
    height: float  # the median word height
    rulings: Sequence[Box]
    owner: dict[int, int] = field(default_factory=dict)  # line index -> row
    inner: list[float] = field(default_factory=list)  # gaps between the lines of one label
    outer: list[float] = field(default_factory=list)  # gaps between two rows' labels


def _numeric(text: str) -> bool:
    """Return True when a cell's text is a number."""
    text = unicodedata.normalize("NFKC", str(text or "")).strip()
    return bool(text) and bool(_NUMBER.match(text))


def _digits(text: str) -> str:
    """Return the digits of a text, in order."""
    return "".join(ch for ch in unicodedata.normalize("NFKC", str(text or "")) if ch.isdigit())


def _is_number_phrase(phrase: Phrase) -> bool:
    """Return True when every word of a phrase is a number (or a dash) and it holds a digit."""
    numeric = all(_numeric(w.text) or not w.text.strip("-–—") for w in phrase.words)
    return numeric and bool(_digits("".join(w.text for w in phrase.words)))


def _lines_of(words: list[Word]) -> list[_Line]:
    """Return words grouped into printed lines by vertical centre, top to bottom."""
    lines: list[_Line] = []
    for word in sorted(words, key=lambda w: w.centre[1]):
        middle = word.centre[1]
        if lines and abs(middle - lines[-1].middle) <= 0.45 * max(word.height, 1):
            lines[-1].words.append(word)
            lines[-1].top, lines[-1].bottom = min(lines[-1].top, word.top), max(lines[-1].bottom, word.bottom)
        else:
            lines.append(_Line([word], middle, word.top, word.bottom))
    return lines


def _column_roles(grid: Grid, header: int) -> tuple[list[int], list[int]]:
    """Return the value columns (mostly numbers) and the label columns (mostly text) of the body."""
    body = grid[header:]
    width = max((len(row) for row in grid), default=0)
    numeric = [sum(_numeric(row[j]) for row in body if j < len(row)) for j in range(width)]
    text = [sum(bool(row[j].strip()) and not _numeric(row[j]) for row in body if j < len(row)) for j in range(width)]
    values = [j for j in range(width) if numeric[j] and numeric[j] >= text[j]]
    labels = [j for j in range(width) if text[j] > numeric[j]]
    return values, labels


def _value_bands(grid: Grid, header: int, values: list[int], phrases: list[Phrase]) -> dict[int, tuple[float, float]]:
    """Return the band of each row holding values: the line printing most of its numbers, rows in order down the page."""
    numbers = [(p, _digits("".join(w.text for w in p.words))) for p in phrases if _is_number_phrase(p)]
    bands, last = {}, -1e9
    for i in range(header, len(grid)):
        wanted = Counter(
            _digits(grid[i][j]) for j in values if j < len(grid[i]) and _numeric(grid[i][j]) and _digits(grid[i][j])
        )
        if not wanted:
            continue
        by_line: dict[int, list[tuple[Phrase, str]]] = {}
        for phrase, digits in numbers:
            if digits in wanted and phrase.centre[1] > last:
                y = round(phrase.centre[1])
                key = next((k for k in by_line if abs(k - y) <= 3), y)
                by_line.setdefault(key, []).append((phrase, digits))
        keys = set(wanted)
        best = max(by_line.values(), key=lambda e: (_matched(e, keys), -min(p.top for p, _ in e)), default=None)
        if not best or _matched(best, keys) < max(1, min(2, len(wanted))):
            continue
        bands[i] = (min(p.top for p, _ in best), max(p.bottom for p, _ in best))
        last = bands[i][1]  # the next row's numbers are printed below this band
    return bands


def _matched(entries: list[tuple[Phrase, str]], wanted: set[str]) -> int:
    """Return how many of the wanted numbers a line's phrases print."""
    return len({digits for _, digits in entries} & wanted)


def _label_column(grid: Grid, header: int, values: list[int], labels: list[int]) -> int:
    """Return the row label column: the text column with the most distinct entries, the nearest to the values on a tie."""

    def distinct(j: int) -> int:
        """Return how many distinct text entries column ``j`` has in the body."""
        return len(
            {row[j].strip() for row in grid[header:] if j < len(row) and row[j].strip() and not _numeric(row[j])}
        )

    return max(labels, key=lambda j: (distinct(j), -min(abs(j - v) for v in values)))


def _label_vocabulary(grid: Grid, header: int, label: int) -> Counter:
    """Return the label column's tokens; a cell repeated from a neighbouring column (a span) is printed elsewhere."""

    def own(row: list[str]) -> str:
        """Return a row's label cell, empty when it repeats a neighbouring column (a span)."""
        text = row[label] if label < len(row) else ""
        spanned = (label > 0 and row[label - 1] == text) or (label + 1 < len(row) and row[label + 1] == text)
        return "" if spanned else text

    vocabulary = Counter(t for row in grid[header:] for t in text_tokens(own(row)))
    return vocabulary or Counter(t for row in grid[header:] if label < len(row) for t in text_tokens(row[label]))


def _is_right_to_left(words: list[Word]) -> bool:
    """Return True when most letters of the words are right-to-left."""
    letters = [ch for w in words for ch in w.text if ch.isalpha()]
    rtl = sum("֐" <= ch <= "ࣿ" or "יִ" <= ch <= "ﻼ" for ch in letters)
    return bool(letters) and rtl > len(letters) / 2


def _prepare(grid: Grid, words: list[Word], box: Box, rulings: Sequence[Box], report: LabelReport) -> _Table | None:
    """Return the table's label column, value bands and label lines; None when the page gives no hold."""
    header = header_rows(grid)
    values, labels = _column_roles(grid, header)
    if not values or not labels:
        return None
    label = _label_column(grid, header, values, labels)
    inside = words_inside(words, box, margin=1)
    phrases = page_phrases(inside)
    anchors = _value_bands(grid, header, values, phrases)
    value_rows = [i for i in range(header, len(grid)) if any(_numeric(grid[i][j]) for j in values if j < len(grid[i]))]
    if len(anchors) < max(2, 0.8 * len(value_rows)):
        report.reasons.append("value rows not found on the page")
        return None
    vocabulary = _label_vocabulary(grid, header, label)
    first, last = min(a for a, _ in anchors.values()), max(b for _, b in anchors.values())
    height = sorted(w.height for w in inside)[len(inside) // 2] if inside else 8
    candidates = []
    for phrase in phrases:
        tokens = text_tokens(join_words(phrase.words))
        within = first - 3 * height <= phrase.top and phrase.bottom <= last + 3 * height
        if not _is_number_phrase(phrase) and within and tokens and all(t in vocabulary for t in tokens):
            candidates.append(phrase)
    if not candidates:
        return None
    middle = sorted(p.centre[0] for p in candidates)[len(candidates) // 2]
    span = max(p.x1 - p.x0 for p in candidates)
    column = [p for p in candidates if abs(p.centre[0] - middle) <= span]
    lines = _lines_of([w for p in column for w in p.words])
    rtl = _is_right_to_left([w for line in lines for w in line.words])
    return _Table(grid, header, label, anchors, lines, rtl, min(p.x0 for p in column), max(p.x1 for p in column),
                  height, rulings)  # fmt: skip


def regroup_labels(grid: Grid, words: list[Word], box: Box, rulings: Sequence[Box] = ()) -> tuple[Grid, LabelReport]:
    """Return the grid with wrapped row labels put back on their rows, and a report.

    ``grid`` is the refilled table (spans repeated), ``words`` the page's words and ``box`` the table's box, upright.
    The grid comes back unchanged when the page gives no hold (no value rows found, no label column).
    """
    report = LabelReport()
    table = _prepare(grid, words, box, rulings, report) if grid else None
    if table is None:
        return grid, report
    _place_crossing_lines(table)
    _hold_sections(table)
    cases = _place_free_lines(table)
    report.ambiguous = len(cases)
    out, words_of, removed = _rewrite(table, cases, report)
    _check(table, cases, words_of, removed, out, report)
    return out, report


def _place_crossing_lines(table: _Table) -> None:
    """Give each line crossing exactly one value band to that row; measure the label and row spacing."""
    lines, owner = table.lines, table.owner
    for k, line in enumerate(lines):
        crossing = [
            i for i, (top, bottom) in table.anchors.items() if line.top < bottom - 0.5 and line.bottom > top + 0.5
        ]
        if len(crossing) == 1:
            owner[k] = crossing[0]
    for k in range(len(lines) - 1):
        first, second = owner.get(k), owner.get(k + 1)
        if first is None or second is None:
            continue
        (table.inner if first == second else table.outer).append(lines[k + 1].top - lines[k].bottom)


def _outdented(line: _Line, other: _Line, rtl: bool) -> bool:
    """Return True when ``line`` starts further out than ``other`` (left of it, right of it for right-to-left)."""
    if rtl:
        return max(w.x1 for w in line.words) > max(w.x1 for w in other.words) + 1.5
    return min(w.x0 for w in line.words) < min(w.x0 for w in other.words) - 1.5


def _hold_sections(table: _Table) -> None:
    """Hold each label-only row (a section heading, or a value row whose numbers were not found) by its own line.

    A line as tight to a neighbouring row's label as a label's own lines, and not starting further out, is that
    label's start or end instead. With no measure of the row spacing nothing counts as a continuation.
    """
    lines, owner, anchors, label = table.lines, table.owner, table.anchors, table.label
    row_gap = sorted(table.outer)[len(table.outer) // 2] if table.outer else None
    tight = (min(max(table.inner) * 1.3, 0.6 * row_gap) if table.inner else 0.6 * row_gap) if row_gap else -1.0
    value_rows = set(anchors)
    for i in range(table.header, len(table.grid)):
        if i in value_rows or label >= len(table.grid[i]) or not table.grid[i][label].strip():
            continue
        wanted = set(text_tokens(table.grid[i][label]))
        above = max((v for v in value_rows if v < i), default=None)
        below = min((v for v in value_rows if v > i), default=None)
        low = anchors[above][1] - 1 if above is not None else -1e9
        high = anchors[below][0] + 1 if below is not None else 1e9
        for k, line in enumerate(lines):
            if k in owner or not (low <= line.top and line.bottom <= high):
                continue
            own = set(text_tokens(line.text))
            if own and own <= wanted and not _is_continuation(table, k, tight, value_rows):
                owner[k] = i


def _is_continuation(table: _Table, k: int, tight: float, value_rows: set[int]) -> bool:
    """Return True when line ``k`` is tight to a neighbouring value row's label and does not start further out."""
    lines, line = table.lines, table.lines[k]
    for n in (k - 1, k + 1):
        if not 0 <= n < len(lines) or table.owner.get(n) not in value_rows:
            continue
        gap = line.top - lines[n].bottom if n < k else lines[n].top - line.bottom
        if gap <= tight and not _outdented(line, lines[n], table.rtl):
            return True
    return False


def _edge(line: _Line, rtl: bool) -> float:
    """Return where a line starts, growing inwards: x0 left to right, minus x1 right to left."""
    return -max(w.x1 for w in line.words) if rtl else min(w.x0 for w in line.words)


def _hanging_step(table: _Table) -> float | None:
    """Return how much further in a continuation line is set in this table; None when labels wrap flush."""
    shifts = []
    for row in set(table.owner.values()):
        own = sorted((k for k, i in table.owner.items() if i == row), key=lambda k: table.lines[k].top)
        shifts += [_edge(table.lines[k], table.rtl) - _edge(table.lines[own[0]], table.rtl) for k in own[1:]]
    if not shifts:
        return 3.0  # no wrapped label placed yet: only a clear indent counts
    if sum(s >= 1.5 for s in shifts) > len(shifts) / 2:
        return max(1.5, 0.6 * sorted(shifts)[len(shifts) // 2])
    return None


def _indent_cut(table: _Table, sequence: list[int], step: float | None) -> int | None:
    """Return the cut a hanging indent gives: just before the only line at the starting edge followed by indented
    lines alone; None when the cue is off or not exactly one position fits."""
    if step is None:
        return None
    edges = [_edge(table.lines[k], table.rtl) for k in sequence]
    starts = [edge < min(edges) + step for edge in edges]
    if all(starts):
        return None
    fits = [g for g in range(len(sequence) - 1) if starts[g + 1] and not any(starts[g + 2 :])]
    return fits[0] if len(fits) == 1 else None


def _ruled(table: _Table, top: float, bottom: float) -> bool:
    """Return True when a horizontal ruling line between ``top`` and ``bottom`` crosses most of the label column."""
    for x0, y0, x1, y1 in table.rulings:
        horizontal = (x1 - x0) > 3 * (y1 - y0)
        if (
            horizontal
            and top <= (y0 + y1) / 2 <= bottom
            and min(x1, table.x1) - max(x0, table.x0) >= 0.5 * (table.x1 - table.x0)
        ):
            return True
    return False


def _place_free_lines(table: _Table) -> list[list[int]]:
    """Give the lines left between rows to a row; return the runs of free lines nothing could place."""
    lines, owner = table.lines, table.owner
    step = _hanging_step(table)
    undecided = []
    k = 0
    while k < len(lines):
        if k in owner:
            k += 1
            continue
        start = k
        while k < len(lines) and k not in owner:
            k += 1
        free = list(range(start, k))
        before, after = owner.get(start - 1), owner.get(k) if k < len(lines) else None
        if before is None and after is None:
            continue
        if before is None or after is None:  # above the first value row or below the last: joined when close
            gap = lines[k].top - lines[k - 1].bottom if before is None else lines[start].top - lines[start - 1].bottom
            if gap <= (max(table.inner) * 1.3 if table.inner else 0.4 * table.height):
                owner.update((f, after if before is None else before) for f in free)
            continue
        cut = _cut_between(table, [start - 1, *free, k], step)
        if cut is None:
            undecided.append(free)
            continue
        owner.update((f, before if n <= cut else after) for n, f in enumerate(free, 1))
    return undecided


def _cut_between(table: _Table, sequence: list[int], step: float | None) -> int | None:
    """Return the gap index cutting a run of lines between two rows: a ruling line, an indent or a clear gap."""
    lines = table.lines
    gaps = [lines[b].top - lines[a].bottom for a, b in zip(sequence, sequence[1:], strict=False)]
    ruled = [
        g
        for g, (a, b) in enumerate(zip(sequence, sequence[1:], strict=False))
        if _ruled(table, lines[a].bottom - 1, lines[b].top + 1)
    ]
    if len(ruled) == 1:
        return ruled[0]
    indented = _indent_cut(table, sequence, step)
    if indented is not None:
        return indented
    ranked = sorted(range(len(gaps)), key=lambda g: -gaps[g])
    widest, second = ranked[0], (gaps[ranked[1]] if len(gaps) > 1 else 0)
    clear = gaps[widest] >= 1.4 * max(second, 0.1) and gaps[widest] - second >= 1.0
    fits = True
    if table.inner and table.outer:
        midway = (max(table.inner) + min(table.outer)) / 2
        fits = gaps[widest] > midway and all(gaps[g] < midway for g in ranked[1:])
    return widest if clear and fits else None


def _blocked(table: _Table, undecided: list[list[int]]) -> set[int | None]:
    """Return the rows that keep the structure's label: those on either side of an undecided run, then each row whose
    new label would lose a word of the structure's label that no rewritten or kept label holds."""
    blocked = {table.owner.get(run[0] - 1) for run in undecided} | {table.owner.get(run[-1] + 1) for run in undecided}
    while True:
        new: dict[int, Counter] = {}
        for k, row in table.owner.items():
            if row not in blocked:
                new.setdefault(row, Counter()).update(t for w in table.lines[k].words for t in text_tokens(w.text))
        held = sum(new.values(), Counter())
        for i in range(table.header, len(table.grid)):
            if i not in new and table.label < len(table.grid[i]):
                held.update(text_tokens(table.grid[i][table.label]))
        losing = {row for row in new if table.label < len(table.grid[row])
                  and Counter(text_tokens(table.grid[row][table.label])) - held}  # fmt: skip
        if not losing:
            return blocked
        blocked |= losing


def _rewrite(
    table: _Table, undecided: list[list[int]], report: LabelReport
) -> tuple[Grid, dict[int, list[Word]], set[int]]:
    """Write the new labels; drop label-only rows whose words all went to value rows (fragments).

    The rows on either side of an undecided run keep the structure's labels, and so does a row whose new label would
    drop a word the structure placed and no other row takes (a line given to a row that keeps its label is written
    nowhere: Repères p. 2, public finance).
    """
    blocked = _blocked(table, undecided)
    words_of: dict[int, list[Word]] = {}
    for k, row in sorted(table.owner.items()):
        if row not in blocked:
            words_of.setdefault(row, []).extend(table.lines[k].words)
    out = [list(row) for row in table.grid]
    for row, words in words_of.items():
        text = join_words(words)
        if out[row][table.label] != text:
            report.changed_rows += 1
            out[row][table.label] = text
    placed = Counter(t for words in words_of.values() for w in words for t in text_tokens(w.text))
    removed = set()
    for i in range(table.header, len(out)):
        if i in table.anchors or i in words_of or any(_numeric(c) for c in out[i]):
            continue
        own = Counter(text_tokens(out[i][table.label])) if table.label < len(out[i]) else Counter()
        others = [c for j, c in enumerate(out[i]) if j != table.label and c.strip()]
        if own and not others and not own - placed:
            removed.add(i)
    report.removed_rows = len(removed)
    return [row for i, row in enumerate(out) if i not in removed], words_of, removed


def _check(
    table: _Table, undecided: list[list[int]], words_of: dict, removed: set[int], out: Grid, report: LabelReport
) -> None:
    """Record the label checks and the reasons a table's labels may not be trusted."""
    grid, label, lines = table.grid, table.label, table.lines
    first, last = min(a for a, _ in table.anchors.values()), max(b for _, b in table.anchors.values())
    blocked = _blocked(table, undecided)
    skipped = {f for run in undecided for f in run} | {k for k, i in table.owner.items() if i in blocked}
    unplaced = [line.text for k, line in enumerate(lines)
                if k not in table.owner and k not in skipped and first - 0.5 * table.height <= line.top <= last]  # fmt: skip
    empty = [i for i in sorted(table.anchors) if i not in words_of and i not in blocked and not grid[i][label].strip()]
    kept = [i for i in range(table.header, len(grid)) if i not in removed]
    fragments = []
    for n, i in enumerate(kept):
        if i in words_of or i in table.anchors or any(_numeric(c) for c in grid[i]) or not grid[i][label].strip():
            continue
        own = set(text_tokens(grid[i][label]))
        neighbours = [kept[m] for m in (n - 1, n + 1) if 0 <= m < len(kept) and kept[m] in words_of]
        if any(own <= set(text_tokens(grid[j][label])) | set(text_tokens(join_words(words_of[j]))) for j in neighbours):
            fragments.append(i)
    report.checks = {
        "one_label_per_value_row": not empty,
        "no_fragments": not fragments,
        "all_words_used_once": not unplaced,
    }
    if empty:
        report.reasons.append(f"{len(empty)} value rows without a label")
    if unplaced:
        report.reasons.append(f"label lines not placed: {'; '.join(unplaced[:3])}")
    if fragments:
        report.reasons.append("label fragments left as rows")
    if undecided:
        report.reasons.append(f"{len(undecided)} wrapped labels the page geometry cannot place")
