"""Words with their boxes, and the clean-up applied to every word read from a PDF.

A :class:`Word` is a piece of printed text with its box in PDF points (top-left origin). Words come from the PDF's
text layer or from OCR; the text is cleaned (Unicode folding, Arabic tatweel and soft hyphens removed, control
characters dropped) and the PDF's own characters are kept in ``raw`` whenever they differ.

Arabic text layers have two known defects handled here:

- a sign stored after the digits (``2,5-`` for ``-2,5``) in right-to-left documents;
- fonts whose map to Unicode loses some glyphs (U+FFFD): such a word is matched against the clean words of the same
  document and replaced by the most frequent one that fits, or kept as it is when nothing fits for sure.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "BROKEN_GLYPH",
    "Word",
    "clean_text",
    "is_arabic",
    "make_word",
    "repair_broken_word",
    "sign_first",
    "vocabulary",
]

BROKEN_GLYPH = "�"
MAX_BROKEN_GLYPHS = 3  # more in one word is never repaired: the matching cost grows exponentially with them
_BROKEN_RUN = re.compile("�{3,}")
_DROPPED = {ord("ـ"): None, ord("­"): None}  # tatweel (kashida), soft hyphen
_EDGE = re.compile(r"^([^\w�]*)(.*?)([^\w�]*)$", re.S)
_SIN_FAMILY = "سشصض"
_TRAILING_MINUS = re.compile(r"(\d[\d.,   ]*%?)[-−]")
_ARTICLE_PREFIXES = ("وال", "بال", "لل", "ال", "و")


@dataclass(frozen=True)
class Word:
    """A printed word and its box in PDF points, top-left origin.

    ``raw`` holds the PDF's own characters when the clean-up changed them. ``reread`` is set on OCR words only:
    ``"digits_pass"`` for an Arabic page's number read back by two readers that agree, ``"withheld"`` for one they
    did not, ``"ocr"`` for any other OCR word added to a page that has a text layer.
    """

    text: str
    x0: float
    top: float
    x1: float
    bottom: float
    raw: str = ""
    reread: str = ""

    @property
    def height(self) -> float:
        """The word box's height in points."""
        return self.bottom - self.top

    @property
    def width(self) -> float:
        """The word box's width in points."""
        return self.x1 - self.x0

    @property
    def centre(self) -> tuple[float, float]:
        """The word box's centre ``(x, y)`` in points."""
        return (self.x0 + self.x1) / 2, (self.top + self.bottom) / 2


def is_arabic(text: str) -> bool:
    """Return True when ``text`` holds at least one character of the Arabic block."""
    return any("؀" <= character <= "ۿ" for character in text)


def clean_text(text: str) -> str:
    """Return ``text`` folded with NFKC, without tatweel, soft hyphens, control characters or runs of three or more
    broken glyphs (unmapped glyphs with nothing left to recover), stripped."""
    folded = _BROKEN_RUN.sub("", unicodedata.normalize("NFKC", text).translate(_DROPPED))
    kept = (character for character in folded if unicodedata.category(character) != "Cc" or character.isspace())
    return "".join(kept).strip()


def make_word(raw: str, x0: float, top: float, x1: float, bottom: float) -> Word:
    """Return a :class:`Word` with cleaned text, keeping ``raw`` only when the clean-up changed it."""
    text = clean_text(raw)
    return Word(text, x0, top, x1, bottom, raw="" if text == raw else raw)


def sign_first(text: str) -> str | None:
    """Return a number stored with its sign after the digits (``2,5-``) with the sign in front (``-2,5``).

    Returns None when ``text`` is not such a number, or is a year before a dash (a period, ``2025-``). The caller
    checks that the word is not the start of a range printed in running text (``4- 5 ans``).
    """
    match = _TRAILING_MINUS.fullmatch(text)
    if not match or re.fullmatch(r"(19|20)\d\d", match.group(1)):
        return None
    return "-" + match.group(1)


def vocabulary(texts: Iterable[str]) -> Counter:
    """Count the clean words (no broken glyph) of a document, punctuation stripped.

    A word printed only with an article or conjunction prefix also counts without it, as a broken word may lack it.
    """
    counts: Counter = Counter()
    for text in texts:
        if BROKEN_GLYPH in text:
            continue
        core = _EDGE.match(text).group(2)
        if not core:
            continue
        counts[core] += 1
        prefix = next((p for p in _ARTICLE_PREFIXES if core.startswith(p) and len(core) - len(p) >= 3), None)
        if prefix:
            counts[core[len(prefix) :]] += 1
    return counts


def repair_broken_word(text: str, counts: Counter) -> str | None:
    """Return the document word that fits a word with broken glyphs, punctuation kept; None when none fits for sure."""
    if BROKEN_GLYPH not in text:
        return text
    lead, core, tail = _EDGE.match(text).groups()
    if len(core.replace(BROKEN_GLYPH, "")) < 3 or core.count(BROKEN_GLYPH) > MAX_BROKEN_GLYPHS:
        return None
    found = _best_match(core, counts)
    if found is None:
        prefix = next((p for p in _ARTICLE_PREFIXES if core.startswith(p) and len(core) - len(p) >= 4), None)
        rest = _best_match(core[len(prefix) :], counts) if prefix else None
        found = prefix + rest if rest else None
    return None if found is None else lead + found + tail


def _broken_pattern(core: str) -> re.Pattern:
    """Return the regular expression a broken word's intact form must match."""
    parts, index = [], 0
    while index < len(core):
        character = core[index]
        if character == BROKEN_GLYPH and index + 1 < len(core) and core[index + 1] in _SIN_FAMILY:
            parts.append(f"ا?[{_SIN_FAMILY}]")  # a broken sin-family pair, possibly after a lost alef
            index += 2
            continue
        if character == BROKEN_GLYPH:
            parts.append(".?")  # a lone broken glyph: a lost letter (mostly waw), or nothing
        elif character == "ل":
            parts.append("لا?")  # lam-alef ligature read as lam alone
        else:
            parts.append(re.escape(character))
        index += 1
    return re.compile("".join(parts) + "$")


def _best_match(core: str, counts: Counter) -> str | None:
    """Return the most frequent document word fitting ``core``; None when none fits or two fit about as well."""
    pattern = _broken_pattern(core)
    shortest = len(core) - 2 * core.count(BROKEN_GLYPH)
    longest = len(core) + core.count("ل") + core.count(BROKEN_GLYPH)
    hits = sorted(
        ((count, word) for word, count in counts.items() if shortest <= len(word) <= longest and pattern.match(word)),
        reverse=True,
    )
    if not hits or (len(hits) > 1 and hits[1][0] * 2 > hits[0][0]):
        return None
    return hits[0][1]
