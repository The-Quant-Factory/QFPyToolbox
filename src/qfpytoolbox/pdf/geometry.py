"""Grouping words into lines, phrases and reading order. Shared by every step that places words.

All coordinates are PDF points with a top-left origin. A *line* is words whose vertical centres are within 0.45 of a
word's height; a *phrase* is a run of words on one line with gaps under half a word's height (one visual cell).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence

from qfpytoolbox.pdf.words import Word

__all__ = [
    "Box",
    "box_overlap_area",
    "centre_inside",
    "group_lines",
    "join_words",
    "line_tokens",
    "split_phrases",
    "text_tokens",
    "words_inside",
]

Box = tuple[float, float, float, float]
_FOOTNOTE_MARK = re.compile(r"\*{1,3}|\(\d{1,2}\)")


def centre_inside(word: Word, box: Sequence[float], margin: float = 0.0) -> bool:
    """Return True when the word's centre lies inside ``box`` grown by ``margin`` points."""
    x, y = word.centre
    return box[0] - margin <= x <= box[2] + margin and box[1] - margin <= y <= box[3] + margin


def words_inside(words: Iterable[Word], box: Sequence[float], margin: float = 0.0) -> list[Word]:
    """Return the words whose centre lies inside ``box`` grown by ``margin`` points."""
    return [word for word in words if centre_inside(word, box, margin)]


def box_overlap_area(first: Sequence[float], second: Sequence[float]) -> float:
    """Return the area two boxes share, 0 when they do not overlap."""
    width = min(first[2], second[2]) - max(first[0], second[0])
    height = min(first[3], second[3]) - max(first[1], second[1])
    return width * height if width > 0 and height > 0 else 0.0


def text_tokens(text: str) -> list[str]:
    """Return the letter runs and digit runs of ``text``, case-folded (``income¹`` gives ``income`` and ``1``)."""
    return re.findall(r"[^\W\d_]+|\d+", unicodedata.normalize("NFKC", text or "").casefold())


def group_lines(words: Iterable[Word]) -> list[list[Word]]:
    """Return the words grouped into printed lines, top to bottom (each line in the order the words came)."""
    lines: list[tuple[float, list[Word]]] = []
    for word in sorted(words, key=lambda w: w.centre[1]):
        middle = word.centre[1]
        if lines and abs(middle - lines[-1][0]) <= 0.45 * max(word.height, 1):
            lines[-1][1].append(word)
        else:
            lines.append((middle, [word]))
    return [line for _, line in lines]


def split_phrases(line: Iterable[Word], gap: float = 0.5) -> list[list[Word]]:
    """Return one line's words, left to right, cut wherever the gap exceeds ``gap`` times a word's height."""
    phrases: list[list[Word]] = []
    run: list[Word] = []
    for word in sorted(line, key=lambda w: w.x0):
        if run and word.x0 - run[-1].x1 > gap * max(word.height, 1):
            phrases.append(run)
            run = []
        run.append(word)
    if run:
        phrases.append(run)
    return phrases


def line_tokens(words: Iterable[Word], box: Sequence[float]) -> list[str]:
    """Return the printed phrases inside ``box`` in reading order: a table's or chart's tokens."""
    return [join_words(phrase) for line in group_lines(words_inside(words, box)) for phrase in split_phrases(line)]


def _line_middle(word: Word, words: Sequence[Word]) -> float:
    """Return where a word sits for line grouping; a footnote mark touching a word sits on that word's line."""
    if _FOOTNOTE_MARK.fullmatch(word.text):
        for other in words:
            touching = abs(other.x1 - word.x0) <= 1.5 or abs(word.x1 - other.x0) <= 1.5
            overlapping = other.bottom > word.top and other.top < word.bottom
            if other is not word and not _FOOTNOTE_MARK.fullmatch(other.text) and overlapping and touching:
                return other.centre[1]
    return word.centre[1]


def _is_right_to_left(line: Sequence[Word]) -> bool:
    """Return True when most words of a line hold Arabic letters."""
    return sum(any("؀" <= ch <= "ۿ" for ch in word.text) for word in line) > len(line) / 2


def join_words(words: Sequence[Word]) -> str:
    """Return the text of one cell or block: lines top to bottom, words left to right (right to left for Arabic).

    A raised mark (``2023*``, ``Santé(1)``) is smaller than its word and overlaps it vertically: it shares the word's
    line and never comes out first.
    """
    middles = {id(word): _line_middle(word, words) for word in words}
    lines: list[list] = []  # [middle, words, top, bottom]
    for word in sorted(words, key=lambda w: middles[id(w)]):
        middle = middles[id(word)]
        if lines:
            line_middle, _, top, bottom = lines[-1]
            smaller, larger = sorted((word.height, bottom - top))
            raised = smaller < 0.85 * larger and word.bottom > top and word.top < bottom
            if abs(middle - line_middle) <= 0.5 * max(word.height, 1) or raised:
                lines[-1][1].append(word)
                if word.height > bottom - top:
                    lines[-1][0] = middle
                lines[-1][2], lines[-1][3] = min(top, word.top), max(bottom, word.bottom)
                continue
        lines.append([middle, [word], word.top, word.bottom])
    texts = []
    for _, line, _, _ in lines:
        ordered = sorted(line, key=lambda w: w.x0, reverse=_is_right_to_left(line))
        texts.append(" ".join(word.text for word in ordered))
    return " ".join(texts)
