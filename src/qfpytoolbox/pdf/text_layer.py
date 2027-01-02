"""A PDF's own text layer, as words with boxes in PDF points (top-left origin).

docling-parse gives the best words, but it can hang on some files (a World Bank report's page 6 never returns) and,
being native code, could crash. It therefore runs in a child process with a time limit per page; a page that times
out, or a crash, is tried once more, alone and with more time (a busy or paused computer makes any page slow), then
read with pdfium, which can lose a table's words. Every page then goes through the clean-up in
:mod:`~qfpytoolbox.pdf.text_cleanup`, digits docling-parse reversed in Arabic words are restored from pdfium's text,
and words with broken glyphs are repaired from the document's own vocabulary.

:func:`glyph_name_words` finds font glyph names leaked into the text (``arHamzaAboveCCMP``, ``u06A10649``), the
sign of a text layer whose letters cannot be trusted.
"""

from __future__ import annotations

import json
import queue
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field

from qfpytoolbox.pdf.text_cleanup import clean_page_words, decode_glyph_names, repair_reversed_digits
from qfpytoolbox.pdf.words import BROKEN_GLYPH, Word, clean_text, make_word, repair_broken_word, vocabulary

__all__ = ["GLYPH_NAME", "TextLayer", "glyph_name_words", "pdfium_page_text", "pdfium_words", "read_text_layer"]

GLYPH_NAME = re.compile(
    r"(?<![A-Za-z])(?:u[0-9A-Fa-f]{4,}|uni[0-9A-Fa-f]{4,}|ar[A-Z][A-Za-z]{3,}|[A-Za-z]+CCMP|glyph\d+)"
)
_STARTUP_SECONDS = 30.0  # the child's start, docling-parse's import and the document's load
_RETRY_TIMES = 3  # a second try's time, in page limits
_RETRY_BUDGET_TIMES = 10  # and all the second tries' of a file: pages that always hang must not hold it


@dataclass
class TextLayer:
    """The text layer of the pages asked for, and how it was read."""

    words: dict[int, list[Word]]
    fallback_pages: list[int] = field(default_factory=list)  # read with pdfium: docling-parse timed out or failed
    glyph_names: dict[int, int] = field(default_factory=dict)  # page: words whose leaked glyph names were decoded
    notes: list[str] = field(default_factory=list)


def glyph_name_words(words: list[Word]) -> list[Word]:
    """Return the words holding a font glyph name instead of printed text."""
    return [word for word in words if GLYPH_NAME.search(word.text)]


def pdfium_page_text(document, page_number: int) -> str:
    """Return pdfium's plain text of one page of an open ``pypdfium2.PdfDocument``."""
    textpage = document[page_number - 1].get_textpage()
    try:
        return textpage.get_text_range()
    finally:
        textpage.close()


def pdfium_words(document, page_number: int) -> list[Word]:
    """Return one page's words read with pdfium, split at spaces, gaps and line changes."""
    page = document[page_number - 1]
    height = page.get_height()
    textpage = page.get_textpage()
    words: list[Word] = []
    characters: list[str] = []
    box: list[float] | None = None

    def flush() -> None:
        """Add the word being built, when it has readable text."""
        if box and clean_text("".join(characters)):
            words.append(make_word("".join(characters), box[0], height - box[3], box[2], height - box[1]))

    for index in range(textpage.count_chars()):
        character = textpage.get_text_range(index, 1)
        if not character or character.isspace() or character in "\r\n\x02":
            flush()
            characters, box = [], None
            continue
        left, bottom, right, top = textpage.get_charbox(index, loose=True)
        size = max(top - bottom, 1)
        if box and _starts_new_word(box, (left, bottom, right, top), size):
            flush()
            characters, box = [], None
        characters.append(character)
        box = [left, bottom, right, top] if box is None else _union(box, (left, bottom, right, top))
    flush()
    textpage.close()
    return words


def _starts_new_word(box: list[float], character: tuple[float, float, float, float], size: float) -> bool:
    """Return True when a character is a gap or a line away from the word being built."""
    left, bottom, right, top = character
    gap = left - box[2] > 0.25 * size or box[0] - right > 0.25 * size
    return gap or abs((bottom + top) - (box[1] + box[3])) / 2 > 0.5 * size


def _union(box: list[float], character: tuple[float, float, float, float]) -> list[float]:
    """Return the smallest box holding ``box`` and the character's box."""
    return [min(box[0], character[0]), min(box[1], character[1]), max(box[2], character[2]), max(box[3], character[3])]


class _DoclingProcess:
    """A docling-parse child process answering page requests, killed when one takes too long."""

    def __init__(self, path: str) -> None:
        """Start the docling-parse child process on a file."""
        command = [sys.executable, "-m", "qfpytoolbox.pdf._docling_worker", path]
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
        )
        self.lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._read_lines, daemon=True).start()
        self.started = False

    def _read_lines(self) -> None:
        """Forward the child's output lines to the queue; None marks its end."""
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def page(self, page_number: int, seconds: float) -> list[list] | None:
        """Return the raw words of a page, or None when the page took longer than ``seconds`` or the child failed."""
        limit = seconds + (0 if self.started else _STARTUP_SECONDS)
        self.started = True
        try:
            self.process.stdin.write(f"{page_number}\n")
            self.process.stdin.flush()
            line = self.lines.get(timeout=limit)
        except (BrokenPipeError, OSError, queue.Empty):
            return None
        return None if line is None else json.loads(line)

    def close(self) -> None:
        """Stop the child, killing it if it does not end by itself."""
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()


def _docling_words(path: str, page_numbers: list[int], page_seconds: float) -> tuple[dict[int, list], list[int]]:
    """Return the raw docling-parse words per page, and the pages it could not read in time."""
    raw: dict[int, list] = {}
    failed: list[int] = []
    remaining = list(page_numbers)
    while remaining:
        worker = _DoclingProcess(path)
        try:
            while remaining:
                page_number = remaining.pop(0)
                words = worker.page(page_number, page_seconds)
                if words is None:
                    failed.append(page_number)
                    break  # the child is stuck or gone: a new one reads the remaining pages
                raw[page_number] = words
        finally:
            worker.close()
    return raw, failed


def _retried(path: str, failed: list[int], page_seconds: float) -> dict[int, list]:
    """Return the raw words of the failed pages that a second try reads, each in a process of its own."""
    raw: dict[int, list] = {}
    deadline = time.monotonic() + _RETRY_BUDGET_TIMES * page_seconds
    for page_number in failed:
        left = deadline - time.monotonic()
        if left <= 0:
            break
        raw.update(_docling_words(path, [page_number], min(_RETRY_TIMES * page_seconds, left))[0])
    return raw


def read_text_layer(path: str, page_numbers: list[int], page_seconds: float = 30.0) -> TextLayer:
    """Return the cleaned text layer of ``page_numbers`` (1-based) of the PDF at ``path``.

    Each page gets at most ``page_seconds`` in docling-parse, then a second try with more; pages that fail both are
    read with pdfium (``fallback_pages``).
    """
    import pypdfium2  # noqa: PLC0415

    started = time.monotonic()
    raw, slow = _docling_words(path, page_numbers, page_seconds)
    raw.update(_retried(path, slow, page_seconds))
    failed = [number for number in slow if number not in raw]
    layer = TextLayer(words={}, fallback_pages=failed)
    with pypdfium2.PdfDocument(path) as document:
        for page_number in page_numbers:
            words, decoded = _page_words(document, page_number, raw.get(page_number))
            layer.words[page_number] = words
            if decoded:
                layer.glyph_names[page_number] = decoded
        if any(BROKEN_GLYPH in word.text for words in layer.words.values() for word in words):
            _repair_broken_glyphs(layer, document)
    if len(failed) < len(slow):
        layer.notes.append(f"pages read at the second try: {[number for number in slow if number in raw]}")
    if failed:
        layer.notes.append(f"pages read with pdfium, docling-parse too slow ({page_seconds:g} s) or failed: {failed}")
    layer.notes.append(f"text layer read in {time.monotonic() - started:.1f} s")
    return layer


def _page_words(document, page_number: int, raw_words: list[list] | None) -> tuple[list[Word], int]:
    """Return a page's cleaned words (docling-parse's when given, else pdfium's) and how many held glyph names."""
    if raw_words is None:
        words = pdfium_words(document, page_number)
    else:
        words = [word for word in (make_word(*entry) for entry in raw_words) if word.text]
        words = repair_reversed_digits(words, pdfium_page_text(document, page_number))
    words, decoded = decode_glyph_names(words)
    return clean_page_words(words), decoded


def _repair_broken_glyphs(layer: TextLayer, document) -> None:
    """Replace words with broken glyphs by the document word that fits them, from every page's vocabulary.

    Pages not asked for contribute pdfium's words (fast), so a page subset never re-runs the slow parser.
    """
    others = [number for number in range(1, len(document) + 1) if number not in layer.words]
    texts = [word.text for words in layer.words.values() for word in words]
    texts += [word.text for number in others for word in _page_words(document, number, None)[0]]
    counts = vocabulary(texts)
    repaired: dict[str, str | None] = {}
    for words in layer.words.values():
        for index, word in enumerate(words):
            if BROKEN_GLYPH not in word.text:
                continue
            if word.text not in repaired:
                repaired[word.text] = repair_broken_word(word.text, counts)
            fixed = repaired[word.text]
            if fixed:
                words[index] = Word(fixed, word.x0, word.top, word.x1, word.bottom, raw=word.raw or word.text)
