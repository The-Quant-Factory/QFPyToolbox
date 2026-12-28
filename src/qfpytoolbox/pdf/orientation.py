"""Pages and tables whose text is not upright.

A page can show its text sideways or upside down: a ``/Rotate`` that does not match how the content was drawn, or a
sheet scanned the wrong way round. Read as it is, its lines come in the wrong order. Angles are clockwise
(0, 90, 180, 270): how far the text is turned, as displayed.

- :func:`page_text_angle`: a born-digital page's angle from pdfium's character angles and its ``/Rotate``;
- :func:`scan_angle_and_script`: a scanned page's angle and script (``arabic`` or ``latin``) from a few of its
  longest lines read both ways;
- :func:`upright_copy`: a temporary copy of the PDF whose turned pages display upright, so every later step sees
  them upright;
- :func:`upright_table`: a table printed sideways on an upright page (a landscape annex), with its words, box,
  image and ruling lines turned so it reads upright.
"""

from __future__ import annotations

import contextlib
import math
import os
import tempfile
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

from qfpytoolbox.pdf.geometry import Box
from qfpytoolbox.pdf.words import Word, is_arabic

__all__ = [
    "UprightTable",
    "page_text_angle",
    "scan_angle_and_script",
    "table_text_angle",
    "turn_box",
    "turn_words",
    "unturn_box",
    "upright_copy",
    "upright_table",
]

SAMPLE_LINES = 4
TRUSTED = 0.85  # the first reading is kept when the recognisers trust it this much; else the other way is read too


# -- pages -------------------------------------------------------------------------------------------------------


def page_text_angle(document, page_number: int) -> int:
    """Return the clockwise angle of a born-digital page's text as displayed (0 when it has no text).

    pdfium gives each character's angle in the page's own space; the page's ``/Rotate`` turns it on display. The
    angle most characters share wins, when they are 60% or more.
    """
    counts = _angle_counts(document, page_number, None)
    total = sum(counts.values())
    if not total:
        return 0
    angle, count = counts.most_common(1)[0]
    return angle if count >= 0.6 * total else 0


def _longest_line_crops(image, boxes: list) -> tuple[list, list[Box]]:
    """Return the longest detected lines as axis-aligned crops, and every line's box."""
    rects = [(min(p[0] for p in box), min(p[1] for p in box), max(p[0] for p in box), max(p[1] for p in box))
             for box in boxes]  # fmt: skip
    longest = sorted(rects, key=lambda r: -max(r[2] - r[0], r[3] - r[1]))[:SAMPLE_LINES]
    return [image.crop(tuple(int(value) for value in rect)) for rect in longest], rects


def _read_crops(engine, crops: list) -> tuple[str, float]:
    """Return the text of line crops read by one engine, and the mean score."""
    texts, scores = [], []
    for crop in crops:
        text, score = engine.recognise(crop)
        if text:
            texts.append(text)
            scores.append(score)
    return " ".join(texts), (sum(scores) / len(scores) if scores else 0.0)


def scan_angle_and_script(image, latin, arabic) -> tuple[int, str]:
    """Return ``(angle, script)`` of a scanned page image, using the Latin and Arabic OCR engines.

    The script cannot come from the scores (the Arabic model reads French at 0.976 against 0.981): the lines read by
    the Arabic model are Arabic when they hold Arabic letters.
    """
    small = image.convert("RGB").resize((max(1, image.width // 2), max(1, image.height // 2)))
    boxes = [[(x * 2, y * 2) for x, y in box] for box in latin.detect_line_boxes(small)]
    if not boxes:
        return 0, "latin"
    crops, rects = _longest_line_crops(image, boxes)
    tall = sum((r[3] - r[1]) > 1.5 * (r[2] - r[0]) for r in rects)
    best: tuple[float, int, str] | None = None
    for angle in (90, 270) if tall > len(rects) / 2 else (0, 180):
        upright = [crop.rotate(angle, expand=True, fillcolor="white") for crop in crops]  # undo a clockwise turn
        _, latin_score = _read_crops(latin, upright)
        arabic_text, arabic_score = _read_crops(arabic, upright)
        score = max(latin_score, arabic_score)
        if best is None or score > best[0]:
            best = (score, angle, arabic_text)
        if score >= TRUSTED:
            break
    _, angle, arabic_text = best
    return angle, ("arabic" if is_arabic(arabic_text) else "latin")


@contextlib.contextmanager
def upright_copy(path: str, angles: dict[int, int]) -> Iterator[str]:
    """Yield ``path`` itself when every angle is 0, else a temporary copy whose turned pages display upright."""
    turned = {number: angle for number, angle in angles.items() if angle}
    if not turned:
        yield path
        return
    import pypdfium2  # noqa: PLC0415

    document = pypdfium2.PdfDocument(path)
    for number, angle in turned.items():
        page = document[number - 1]
        page.set_rotation((page.get_rotation() - angle) % 360)
    handle, copy_path = tempfile.mkstemp(suffix=".pdf")
    os.close(handle)
    try:
        document.save(copy_path)
        document.close()
        yield copy_path
    finally:
        with contextlib.suppress(OSError):
            os.unlink(copy_path)


# -- tables printed sideways ---------------------------------------------------------------------------------------


@dataclass
class UprightTable:
    """A table as the structure model and the refill see it: always upright."""

    angle: int  # the text angle found in the table (0 when already upright)
    box: Box  # the table box in upright coordinates, points
    words: list[Word]  # the page's words in upright coordinates
    image: object  # the page render turned upright, None when none was given
    page_size: tuple[float, float]  # (width, height) of the page as printed, points
    rulings: list[Box] | None = None  # ruling lines as thin boxes, upright
    seams: list[Box] | None = None  # the rulings that are only where two fills of one colour meet, upright

    def to_page(self, box: Sequence[float]) -> Box:
        """Return a box found in the upright table in the page's own coordinates."""
        return unturn_box(box, self.angle, *self.page_size)


def upright_table(
    document, page_number: int, box: Box, words: list[Word], image=None, rulings=None, seams=None
) -> UprightTable:
    """Return a table turned upright: ``box`` on the page as printed, the page's words, render, ruling lines and fill
    seams.

    Every table goes through it; an upright table comes back unchanged.
    """
    width, height = document[page_number - 1].get_size()
    angle = table_text_angle(document, page_number, box)
    turned_rulings = None if rulings is None else [turn_box(ruling, angle, width, height) for ruling in rulings]
    turned_seams = None if seams is None else [turn_box(seam, angle, width, height) for seam in seams]
    return UprightTable(
        angle,
        turn_box(box, angle, width, height),
        turn_words(words, angle, width, height),
        None if image is None else _turn_image(image, angle),
        (width, height),
        turned_rulings,
        turned_seams,
    )


def table_text_angle(document, page_number: int, box: Box | None = None) -> int:
    """Return the angle most characters inside ``box`` (the whole page when None) are written at.

    Give the table's box: a page can carry more hidden or sideways text than its table.
    """
    counts = _angle_counts(document, page_number, box)
    return max(counts.items(), key=lambda item: item[1], default=(0, 0))[0]


def _angle_counts(document, page_number: int, box: Box | None) -> Counter:
    """Count the characters inside ``box`` (displayed points, top-left origin) by displayed angle, a quarter turn
    each: pdfium's angle in the page's own space plus the page's ``/Rotate``."""
    import pypdfium2.raw as pdfium_raw  # noqa: PLC0415

    angles: Counter = Counter()
    page = document[page_number - 1]
    rotation = page.get_rotation()
    width, height = page.get_size()
    own_box = None if box is None else _to_page_space(box, rotation, width, height)
    text_page = page.get_textpage()
    try:
        for index in range(text_page.count_chars()):
            angle = pdfium_raw.FPDFText_GetCharAngle(text_page, index)
            if angle < 0 or text_page.get_text_range(index, 1).isspace():
                continue
            if own_box is not None:
                left, bottom, right, top = text_page.get_charbox(index)
                x, y = (left + right) / 2, (bottom + top) / 2
                if not (own_box[0] <= x <= own_box[2] and own_box[1] <= y <= own_box[3]):
                    continue
            angles[(round(math.degrees(angle) / 90) % 4 * 90 + rotation) % 360] += 1
    finally:
        text_page.close()
    return angles


def _to_page_space(box: Sequence[float], rotation: int, width: float, height: float) -> Box:
    """Return a displayed box (top-left origin, displayed ``width`` x ``height``) in the page's own space
    (bottom-left origin, before ``/Rotate``), as ``(x0, y0, x1, y1)``."""
    own_width, own_height = (height, width) if rotation in (90, 270) else (width, height)

    def point(x: float, y: float) -> tuple[float, float]:
        """Return one displayed point in the page's own space."""
        if rotation == 90:
            return y, x
        if rotation == 180:
            return own_width - x, y
        if rotation == 270:
            return own_width - y, own_height - x
        return x, own_height - y

    corners = [point(box[0], box[1]), point(box[2], box[3])]
    return (
        min(c[0] for c in corners),
        min(c[1] for c in corners),
        max(c[0] for c in corners),
        max(c[1] for c in corners),
    )


def turn_words(words: Sequence[Word], angle: int, width: float, height: float) -> list[Word]:
    """Return words in the turned page's coordinates (``width`` and ``height`` are the page's, in points)."""
    if angle == 270:
        return [replace(w, x0=height - w.bottom, x1=height - w.top, top=w.x0, bottom=w.x1) for w in words]
    if angle == 90:
        return [replace(w, x0=w.top, x1=w.bottom, top=width - w.x1, bottom=width - w.x0) for w in words]
    return list(words)


def turn_box(box: Sequence[float], angle: int, width: float, height: float) -> Box:
    """Return a box in the turned page's coordinates."""
    left, top, right, bottom = box
    if angle == 270:
        return (height - bottom, left, height - top, right)
    if angle == 90:
        return (top, width - right, bottom, width - left)
    return tuple(box)


def unturn_box(box: Sequence[float], angle: int, width: float, height: float) -> Box:
    """Return a box in turned coordinates back on the page (:func:`turn_box` backwards)."""
    left, top, right, bottom = box
    if angle == 270:
        return (top, height - right, bottom, height - left)
    if angle == 90:
        return (width - bottom, left, width - top, right)
    return tuple(box)


def _turn_image(image, angle: int):
    """Return a page render turned like the words (PIL turns counter-clockwise for positive angles)."""
    if angle == 270:
        return image.rotate(-90, expand=True)
    if angle == 90:
        return image.rotate(90, expand=True)
    return image
