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
import unicodedata
from collections.abc import Iterable, Sequence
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
_WORD_GAP = 0.1  # heights: the space between two words (the pieces of one word touch or overlap)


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
    ``reread="ocr"``. MYK-S6-22:

    - OCR words splitting one stretched text-layer word (its ``raw`` holds tatweel) are not taken: OCR reads the
      stretch as a gap and loses letters there; the text-layer word stays.
    - An Arabic letter drawn with no width inside one text-layer word is part of it, at its end when nearer the
      word's left edge, else at its start, when an OCR word over it reads the joined letters (questionnaire p. 5:
      "ينتم" and its final "ي"; not p. 4's "الحالى" and a second "ي").
    - An OCR word covering several whole text-layer words (no damaged word, no glyph without width, a space of at
      least :data:`_WORD_GAP` heights between each) keeps the text layer's words (OCR glued them), marked as read
      again; OCR's letters are not taken either (questionnaire p. 5: "(لا ينتمي" read "(الاينتمي").
    - An OCR word keeps the punctuation the text layer printed around the words it replaces (brackets).
    - One OCR word over one sound text-layer word (no other OCR word over it), reading a strict part of its letters,
      is not taken: OCR lost them (Repères p. 2: "(بمليون" read "(مليون", "الرصيد" read "د"; 134 such words on
      three Arabic files, against 550 damaged words mended).
    """
    layer_words = _with_widthless_letters_joined(layer_words, ocr_words)
    replaceable = [w for w in layer_words if _has_arabic_letter(w.text) and not any(c.isdigit() for c in w.text)]
    replaceable_ids = {id(word) for word in replaceable}
    kept = [word for word in layer_words if id(word) not in replaceable_ids]
    candidates = [
        word
        for word in ocr_words
        if _has_arabic_letter(word.text)
        and any(_covers(word, other) for other in replaceable)
        and not any(_covers(word, other) for other in kept)
    ]
    under = {id(c): [o for o in replaceable if _covers(c, o)] for c in candidates}
    excluded: set[int] = set()
    for word in replaceable:
        if "ـ" in word.raw:
            splitting = [c for c in candidates if any(o is word for o in under[id(c)])]
            if len(splitting) >= 2:
                excluded.update(id(c) for c in splitting)
    over: dict[int, list[Word]] = {}
    for candidate in candidates:
        if id(candidate) not in excluded:
            for word in under[id(candidate)]:
                over.setdefault(id(word), []).append(candidate)
    for candidate in candidates:
        if len(under[id(candidate)]) == 1:
            word = under[id(candidate)][0]
            if (
                len(over.get(id(word), [])) == 1
                and not is_damaged_arabic_word(word.text)
                and _lost_letters(candidate, word)
            ):
                excluded.add(id(candidate))
    taken: list[Word] = []
    replaced: set[int] = set()
    for candidate in candidates:
        if id(candidate) in excluded:
            continue
        ordered = sorted(under[id(candidate)], key=lambda w: -w.x1)  # reading order, right to left
        whole = all(w.width >= 0.5 and not is_damaged_arabic_word(w.text) for w in ordered) and all(
            right.x0 - left.x1 >= _WORD_GAP * max(left.height, right.height)
            for right, left in zip(ordered, ordered[1:], strict=False)
        )  # whole words, not the pieces of one
        if len(ordered) >= 2 and whole:
            taken += [dataclasses.replace(word, reread="ocr") for word in ordered]
        else:
            text = _with_edges(candidate.text, ordered[0].text, ordered[-1].text)
            taken.append(dataclasses.replace(candidate, text=text, reread="ocr"))
        replaced.update(id(word) for word in ordered)
    return [word for word in layer_words if id(word) not in replaced] + taken


def _with_widthless_letters_joined(words: list[Word], ocr_words: Sequence[Word]) -> list[Word]:
    """Return words with each Arabic letter drawn with no width joined to the one word whose box holds it, where an
    OCR word over that word reads the joined letters (questionnaire: some such glyphs are a second copy of a final
    letter, "الحالى" and "ي", and joined would make "الحالىي")."""
    out = list(words)
    for glyph in [w for w in words if w.width < 0.5 and _has_arabic_letter(w.text) and len(w.text) == 1]:
        hosts = [
            w
            for w in out
            if w is not glyph
            and w.width >= 0.5
            and w.x0 <= glyph.x0 <= w.x1
            and min(w.bottom, glyph.bottom) - max(w.top, glyph.top) > 0.5 * glyph.height
        ]
        if len(hosts) != 1:
            continue
        host = hosts[0]
        at_end = glyph.x0 - host.x0 < host.x1 - glyph.x0  # right to left: the left edge ends the word
        text = host.text + glyph.text if at_end else glyph.text + host.text
        if not any(_letters(text) in _letters(ocr.text) for ocr in ocr_words if _covers(ocr, host)):
            continue
        raw = " ".join(filter(None, [host.raw or host.text, glyph.raw or glyph.text]))
        out[out.index(host)] = dataclasses.replace(host, text=text, raw=raw)
        out.remove(glyph)
    return out


def _letters(text: str) -> str:
    """Return a text's letters only."""
    return "".join(c for c in text if c.isalpha())


def _lost_letters(ocr: Word, layer: Word) -> bool:
    """Return True when an OCR word's letters are a strict part of a text-layer word's, in order: OCR lost some."""
    read = [c for c in ocr.text if c.isalpha()]
    printed = iter([c for c in layer.text if c.isalpha()])
    return len(read) < len([c for c in layer.text if c.isalpha()]) and all(c in printed for c in read)


def _edges(text: str) -> tuple[str, str, str]:
    """Return a word's leading punctuation, its core and its trailing punctuation."""
    start, end = 0, len(text)
    while start < end and unicodedata.category(text[start]).startswith("P"):
        start += 1
    while end > start and unicodedata.category(text[end - 1]).startswith("P"):
        end -= 1
    return text[:start], text[start:end], text[end:]


def _with_edges(ocr_text: str, first: str, last: str) -> str:
    """Return an OCR word with the punctuation the text layer printed before ``first`` and after ``last``."""
    lead, core, tail = _edges(ocr_text)
    layer_lead, layer_tail = _edges(first)[0], _edges(last)[2]
    return (layer_lead or lead) + core + (layer_tail or tail)
