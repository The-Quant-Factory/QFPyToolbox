"""Clean-up of the words a PDF parser returns: copies drawn twice, Arabic letters split into their own glyphs,
signs stored after the digits, labels glued to their first value by dot leaders, and digits reversed by the parser.

Every function takes and returns a page's list of :class:`~qfpytoolbox.pdf.words.Word`, in the parser's order.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from qfpytoolbox.pdf.words import Word, clean_text, is_arabic, sign_first

__all__ = [
    "clean_page_words",
    "decode_glyph_names",
    "drop_doubled_short_words",
    "drop_overdrawn_words",
    "join_split_alef",
    "move_trailing_signs",
    "repair_reversed_digits",
    "split_dot_leaders",
]

_SHORT_WORD = re.compile(r"[^\W\d_]{1,3}|\(\S{1,2}\)")
_DOT_LEADER = re.compile(r"^(.*?\S)((?:\s*\.){3,})\s*([-+−]?\(?\d[\d,.]*\)?%?|X)$")
_HAMZA_ALEFS = ("أ", "إ", "آ")


def clean_page_words(words: list[Word]) -> list[Word]:
    """Apply every clean-up of a parser's page in order: copies, split letters, trailing signs, dot leaders."""
    words = drop_overdrawn_words(words)
    words = drop_doubled_short_words(words)
    words = join_split_alef(words)
    words = join_stretched_pieces(words)
    words = move_trailing_signs(words)
    return [piece for word in words for piece in split_dot_leaders(word)]


def join_stretched_pieces(words: list[Word]) -> list[Word]:
    """Join the pieces of a word printed stretched (MYK-S6-22): the text layer can split ``الرمــــــز`` at its tatweel
    into two Arabic words of one line that overlap; one of them holds the tatweel (in ``raw``). Right piece first."""
    words = list(words)
    joined = True
    while joined:
        joined = False
        for a, first in enumerate(words):
            if "ـ" not in first.raw or not is_arabic(first.text):
                continue
            for b, other in enumerate(words):
                if b == a or not is_arabic(other.text):
                    continue
                overlap_x = min(first.x1, other.x1) - max(first.x0, other.x0)
                overlap_y = min(first.bottom, other.bottom) - max(first.top, other.top)
                if overlap_x <= 0 or overlap_y <= 0.5 * min(first.height, other.height):
                    continue
                right, left = (first, other) if first.x1 >= other.x1 else (other, first)
                word = Word(right.text + left.text, min(right.x0, left.x0), min(right.top, left.top),
                            max(right.x1, left.x1), max(right.bottom, left.bottom),
                            raw=(right.raw or right.text) + (left.raw or left.text))  # fmt: skip
                place = min(a, b)
                words = [word if k == place else w for k, w in enumerate(words) if k != max(a, b)]
                joined = True
                break
            if joined:
                break
    return words


def drop_overdrawn_words(words: list[Word]) -> list[Word]:
    """Drop a word whose box overlaps an earlier word with the same text (text drawn twice: fake bold, copies)."""
    kept: list[Word] = []
    seen: dict[str, list[Word]] = {}
    for word in words:
        area = max(word.width * word.height, 1e-6)
        if any(_shared_area(word, other) > 0.05 * area for other in seen.get(word.text, ())):
            continue
        seen.setdefault(word.text, []).append(word)
        kept.append(word)
    return kept


def _shared_area(first: Word, second: Word) -> float:
    """Return the area two word boxes share."""
    width = max(0.0, min(first.x1, second.x1) - max(first.x0, second.x0))
    height = max(0.0, min(first.bottom, second.bottom) - max(first.top, second.top))
    return width * height


def _page_is_sideways(words: Sequence[Word]) -> bool:
    """Return True when most long words are taller than wide (text running down or up the page)."""
    long_words = [word for word in words if len(word.text) >= 4]
    return sum(word.height > word.width for word in long_words) > len(long_words) / 2


def _is_repeat(first: Word, second: Word, sideways: bool) -> bool:
    """Return True when ``second`` repeats ``first`` on the same line, closer than a third of the line height."""
    across_y = min(first.bottom, second.bottom) - max(first.top, second.top)
    across_x = min(first.x1, second.x1) - max(first.x0, second.x0)
    gap_x = max(first.x0, second.x0) - min(first.x1, second.x1)
    gap_y = max(first.top, second.top) - min(first.bottom, second.bottom)
    thick_y, thick_x = min(first.height, second.height), min(first.width, second.width)
    if sideways:
        return across_x > 0.5 * thick_x and 0 <= gap_y < 0.3 * thick_x
    return across_y > 0.5 * thick_y and 0 <= gap_x < 0.3 * thick_y


def drop_doubled_short_words(words: list[Word]) -> list[Word]:
    """Drop the second copy of a short word drawn twice a few points apart (``et et``, ``(1) (1)``)."""
    sideways = _page_is_sideways(words)
    kept: list[Word] = []
    for word in words:
        doubled = _SHORT_WORD.fullmatch(word.text) and any(
            other.text == word.text and _is_repeat(other, word, sideways) for other in kept
        )
        if not doubled:
            kept.append(word)
    return kept


def _touching(word: Word, words: Sequence[Word], side: str) -> Word | None:
    """Return the one Arabic word touching ``word`` on ``side`` (``left``: next in reading order), else None."""
    if word.width > word.height:  # a wide alef is on a page printed sideways: 'left' is 'below'

        def turn(box):
            """Return the box turned."""
            return (-box.bottom, box.x0, -box.top, box.x1)
    else:

        def turn(box):
            """Return the box turned."""
            return (box.x0, box.top, box.x1, box.bottom)

    left, top, right, bottom = turn(word)
    found = []
    for other in words:
        if other is word or not is_arabic(other.text):
            continue
        other_left, other_top, other_right, other_bottom = turn(other)
        gap = left - other_right if side == "left" else other_left - right
        if -1.5 < gap < 0.6 and min(other_bottom, bottom) - max(other_top, top) > 0.5 * (bottom - top):
            found.append(other)
    return found[0] if len(found) == 1 else None


def _joined(first: Word, second: Word) -> Word:
    """Return one word made of ``first`` followed by ``second`` in reading order."""
    return Word(
        first.text + second.text,
        min(first.x0, second.x0),
        min(first.top, second.top),
        max(first.x1, second.x1),
        max(first.bottom, second.bottom),
        raw=(first.raw or first.text) + " " + (second.raw or second.text),
    )


def _replace(words: list[Word], old: Word, new: Word) -> None:
    """Replace ``old`` by ``new`` in place."""
    words[words.index(old)] = new


def _join_lone_alefs(words: list[Word]) -> None:
    """Join a lone alef to the word it touches in reading order; drop it next to a hamza-alef (a stray copy)."""
    for word in [w for w in words if w.text == "ا"]:
        before, after = _touching(word, words, "right"), _touching(word, words, "left")
        if (before and before.text in _HAMZA_ALEFS) or (after and after.text[0] in "أإآ"):
            words.remove(word)
        elif after:
            words.remove(word)
            _replace(words, after, _joined(word, after))


def _join_hamza_alefs(words: list[Word]) -> None:
    """Put a hamza drawn as a mark over an alef in that alef's place, else join it to the word it touches."""
    for word in [w for w in words if w.text in _HAMZA_ALEFS]:
        middle = (word.x0 + word.x1) / 2
        under = [
            other
            for other in words
            if other is not word
            and other.text.startswith("ا")
            and other.x0 <= middle <= other.x1
            and min(other.bottom, word.bottom) - max(other.top, word.top) > 0.5 * word.height
        ]
        if len(under) == 1:
            other = under[0]
            words.remove(word)
            raw = (word.raw or word.text) + " " + (other.raw or other.text)
            merged = Word(word.text + other.text[1:], other.x0, other.top, other.x1, other.bottom, raw=raw)
            _replace(words, other, merged)
            continue
        after = _touching(word, words, "left")
        if after:
            words.remove(word)
            if after.text[0] not in "اأإآ":
                _replace(words, after, _joined(word, after))


def join_split_alef(words: list[Word]) -> list[Word]:
    """Join Arabic letters a font draws as their own glyph back into their word (``ا`` + ``لذي`` is ``الذي``)."""
    out = list(words)
    _join_lone_alefs(out)
    _join_hamza_alefs(out)
    for word in [w for w in out if w.text == "ال"]:  # the article never stands alone
        after = _touching(word, out, "left")
        if after and word in out:
            out.remove(word)
            _replace(out, after, _joined(word, after))
    return out


def move_trailing_signs(words: list[Word]) -> list[Word]:
    """Put a sign stored after the digits in front (``2,5-`` becomes ``-2,5``), for numbers standing alone only."""
    out = []
    for word in words:
        signed = sign_first(word.text)
        if signed is not None and not _inside_running_text(word, words):
            word = Word(signed, word.x0, word.top, word.x1, word.bottom, raw=word.raw or word.text)
        out.append(word)
    return out


def _inside_running_text(word: Word, words: Sequence[Word]) -> bool:
    """Return True when another word sits on the same line within a space of ``word`` (a range in running text)."""
    middle = word.centre[1]
    for other in words:
        if other is word or abs(other.centre[1] - middle) >= 0.3 * word.height:
            continue
        if -1 < other.x0 - word.x1 < 0.6 * word.height or -1 < word.x0 - other.x1 < 0.6 * word.height:
            return True
    return False


def split_dot_leaders(word: Word) -> list[Word]:
    """Split a word joining a row label, dot leaders and the row's first value (``Total. . . . 170,900``) in two."""
    match = _DOT_LEADER.match(word.text)
    if not match or not any(character.isalpha() for character in match.group(1)):
        return [word]
    label, value = match.group(1) + match.group(2), match.group(3)
    length = max(len(word.text), 1)
    split = word.x0 + word.width * len(word.text.rstrip()[: -len(value)].rstrip()) / length
    raw = word.raw or word.text
    value_start = max(split + 0.5, word.x1 - word.width * len(value) / length)
    return [
        Word(label.strip(), word.x0, word.top, split, word.bottom, raw=raw),
        Word(value, value_start, word.top, word.x1, word.bottom, raw=raw),
    ]


_NUMBER_SPAN = re.compile(r"\d[\d.,/\-]*\d|\d")
_DIGIT_RUN = re.compile(r"\d+")


def repair_reversed_digits(words: list[Word], reference_text: str) -> list[Word]:
    """Undo numbers a parser reversed inside right-to-left words, using a second parser's text as reference.

    docling-parse writes ``2023ق`` as ``3202ق`` and ``202-522-2625`` as ``5262-225-202``. A number of three or more
    digits in an Arabic word is reversed when its reversed form appears in ``reference_text`` (pdfium's text of the
    page) and its own form does not; whole numbers first, then each run of digits.
    """
    out = []
    for word in words:
        if is_arabic(word.text) and re.search(r"\d{3}", word.text):
            word = _with_digits_restored(word, reference_text)
        out.append(word)
    return out


def _reversal_supported(text: str, reference_text: str) -> bool:
    """Return True when only the reversed form of ``text`` (three digits or more) is in the reference text."""
    digits = sum(character.isdigit() for character in text)
    return digits >= 3 and text[::-1] in reference_text and text not in reference_text


def _with_digits_restored(word: Word, reference_text: str) -> Word:
    """Return ``word`` with its numbers reversed where the reference text supports only the reversed form."""

    def restore_span(match: re.Match) -> str:
        """Return a number span with its digits restored when pdfium's text supports it."""
        span = match.group(0)
        if _reversal_supported(span, reference_text):
            return span[::-1]
        return _DIGIT_RUN.sub(lambda run: restore_run(run.group(0)), span)

    def restore_run(run: str) -> str:
        """Return a digit run reversed when pdfium's text supports it."""
        return run[::-1] if _reversal_supported(run, reference_text) else run

    text = _NUMBER_SPAN.sub(restore_span, word.text)
    if text == word.text:
        return word
    return Word(text, word.x0, word.top, word.x1, word.bottom, raw=word.raw or word.text, reread=word.reread)


_CODE_POINT_NAME = re.compile(r"(?<![A-Za-z])(?:uni|u)((?:[0-9A-Fa-f]{4})+)")
_MARK_NAME = re.compile(r"ar[A-Z][A-Za-z]*CCMP")


def decode_glyph_names(words: list[Word]) -> tuple[list[Word], int]:
    """Replace font glyph names leaked into the text by what they stand for; return the words and how many changed.

    Code-point names (``uni0627``, ``u06490631``) become their characters. Detached mark glyphs
    (``arHamzaAboveCCMP``, ``arTwoBelowCCMP``: dots and hamzas drawn apart from their letter) are dropped, as their
    letter cannot be rebuilt from the text alone; a word left empty is dropped.
    """
    out, changed = [], 0
    for word in words:
        text = _CODE_POINT_NAME.sub(lambda match: _characters(match.group(1)), word.text)
        text = clean_text(_MARK_NAME.sub("", text))
        if text != word.text:
            text = _restore_dotted_letters(text)
        if text != word.text:
            changed += 1
            if not text:
                continue
            word = Word(text, word.x0, word.top, word.x1, word.bottom, raw=word.raw or word.text, reread=word.reread)
        out.append(word)
    return out, changed


_DOTLESS_INSIDE_WORD = re.compile("ى(?=[ؠ-يٮ-ۓ])")
_DOTLESS_LETTERS = str.maketrans({"ں": "ن", "ڡ": "ف", "ٮ": "ب", "ٯ": "ق"})


def _restore_dotted_letters(text: str) -> str:
    """Put back the dots a font drew as separate glyphs: a dotless yeh inside a word is a yeh, a dotless noon,
    feh, beh or qaf is the dotted letter (Arabic writes none of them dotless)."""
    return _DOTLESS_INSIDE_WORD.sub("ي", text).translate(_DOTLESS_LETTERS)


def _characters(hex_digits: str) -> str:
    """Return the characters a run of 4-digit hexadecimal code points names."""
    return "".join(chr(int(hex_digits[index : index + 4], 16)) for index in range(0, len(hex_digits), 4))
