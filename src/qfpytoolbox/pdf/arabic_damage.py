"""Damaged Arabic in a text layer: how much of it there is, and the Arabic words of a page re-read by OCR.

Some fonts map their glyphs to Unicode wrongly, and the text layer then holds Arabic words no reader can use:

- two-letter shapes split or lost: ``ي ف`` for ``في``, ``ة ر القصي`` for ``القصيرة``;
- a wrong character map: yeh read as a tanwin (``تحدٌد`` for ``تحديد``), feh as a letter Arabic does not use
  (``أهداؾ`` for ``أهداف``).

**Arabic damage** is the share of a page's Arabic words that cannot be whole words: a lone letter other than ``و``,
a word holding a tanwin anywhere but the end of a word that takes one (``أيضاً``), or a word holding a letter that is
not one of the Arabic alphabet's (another alphabet's, or an Arabic-script letter Arabic does not use, ``ؾ``, ``ک``).
A single letter followed by a punctuation sign (``أ)``, ``ب.``) is a list marker, not damage. Correctly encoded
Arabic text stays under 2%; a page at :data:`DAMAGE_LIMIT` or more is re-read.

A damaged page is re-read by OCR, which reads the letters right but withholds or misreads some digits, so the two
readings are merged by :func:`merge_reread`: the page keeps the text layer's numbers and Latin words, and takes
OCR's Arabic words where they cover the text layer's.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterable
from dataclasses import dataclass

from qfpytoolbox.pdf.words import Word

__all__ = [
    "DAMAGE_LIMIT",
    "MIN_ARABIC_WORDS",
    "ArabicDamage",
    "arabic_damage",
    "is_damaged_arabic_word",
    "merge_reread",
    "needs_reread",
]

DAMAGE_LIMIT = 0.05  # correctly encoded Arabic stays under 0.02; broken text layers measure 0.065 to 0.4
MIN_ARABIC_WORDS = 20  # fewer words on a page: the share is too noisy, the whole file decides
ALPHABET = frozenset("ءآأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىي")
TANWIN = frozenset("ًٌٍ")
_FINAL_TANWIN = re.compile("(?:[اةىءأ]ً|ًا)$")  # أيضاً, مكتبةً, هدىً, جزءاً, ملجأً
_EDGE_PUNCTUATION = re.compile(r"^[^\w\u064b-\u0652]+|[^\w\u064b-\u0652]+$|^[\d_]+|[\d_]+$")  # marks kept
_OVERLAP = 0.3  # share of the smaller box two words must share to cover each other


@dataclass(frozen=True)
class ArabicDamage:
    """How many Arabic words were counted, and how many of them cannot be whole words."""

    words: int = 0
    damaged: int = 0

    @property
    def share(self) -> float:
        """The share of damaged Arabic words (0.0 when there is none)."""
        return self.damaged / self.words if self.words else 0.0

    def __add__(self, other: ArabicDamage) -> ArabicDamage:
        """Return the damage of two sets of words together."""
        return ArabicDamage(self.words + other.words, self.damaged + other.damaged)


def _has_arabic_letter(text: str) -> bool:
    """Return True when ``text`` holds a letter of the Arabic Unicode block."""
    return any("؀" <= character <= "ۿ" and character.isalpha() for character in text)


def is_damaged_arabic_word(token: str) -> bool:
    """Return True when one space-free token holding Arabic letters cannot be a whole Arabic word."""
    core = _EDGE_PUNCTUATION.sub("", token)
    letters = [character for character in core if character.isalpha()]
    if len(letters) == 1 and core == token:
        return letters[0] in ALPHABET and letters[0] != "و"
    if TANWIN.intersection(_FINAL_TANWIN.sub("", core)):
        return True
    return any(letter not in ALPHABET for letter in letters)


def arabic_damage(texts: Iterable[str]) -> ArabicDamage:
    """Return the Arabic damage of some texts (word texts, or lines), counted over their space-separated tokens."""
    tokens = [token for text in texts for token in text.split() if _has_arabic_letter(token)]
    return ArabicDamage(len(tokens), sum(is_damaged_arabic_word(token) for token in tokens))


def needs_reread(page: ArabicDamage, file: ArabicDamage) -> bool:
    """Return True when a page's Arabic should be re-read: its own damage reaches :data:`DAMAGE_LIMIT`, or, for a
    page with too few Arabic words to tell, the whole file's does (a font's broken map affects every page)."""
    if page.words >= MIN_ARABIC_WORDS:
        return page.share >= DAMAGE_LIMIT
    return page.words > 0 and file.words >= MIN_ARABIC_WORDS and file.share >= DAMAGE_LIMIT


def _covers(first: Word, second: Word) -> bool:
    """Return True when two word boxes share at least :data:`_OVERLAP` of the smaller one's area.

    A box without width or height (a broken font draws some glyphs with no advance) is covered when its centre lies
    inside the other box.
    """
    flat = [word for word in (first, second) if min(word.width, word.height) < 0.5]
    if flat:
        point, box = (flat[0], second if flat[0] is first else first)
        x, y = point.centre
        return box.x0 - 0.5 <= x <= box.x1 + 0.5 and box.top - 0.5 <= y <= box.bottom + 0.5
    width = min(first.x1, second.x1) - max(first.x0, second.x0)
    height = min(first.bottom, second.bottom) - max(first.top, second.top)
    if width <= 0 or height <= 0:
        return False
    smaller = max(min(first.width * first.height, second.width * second.height), 1e-6)
    return width * height >= _OVERLAP * smaller


def merge_reread(layer_words: list[Word], ocr_words: list[Word]) -> list[Word]:
    """Return a page's text-layer words with their Arabic words replaced by the OCR words covering them.

    The text layer keeps its numbers and Latin words, and any Arabic word holding a digit (OCR withholds digits it
    is unsure of). An OCR word is taken only when it holds Arabic letters, covers a replaceable text-layer word and
    covers no kept one; a text-layer Arabic word no OCR word covers is kept as it is. OCR words are marked
    ``reread="ocr"``.
    """
    replaceable = [w for w in layer_words if _has_arabic_letter(w.text) and not any(c.isdigit() for c in w.text)]
    replaceable_ids = {id(word) for word in replaceable}
    kept = [word for word in layer_words if id(word) not in replaceable_ids]
    taken = [
        dataclasses.replace(word, reread="ocr")
        for word in ocr_words
        if _has_arabic_letter(word.text)
        and any(_covers(word, other) for other in replaceable)
        and not any(_covers(word, other) for other in kept)
    ]
    replaced = {id(other) for other in replaceable if any(_covers(word, other) for word in taken)}
    return [word for word in layer_words if id(word) not in replaced] + taken
