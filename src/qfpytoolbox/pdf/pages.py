"""One page through the pipeline: its words (text layer, or OCR), its regions, and an element for each region.

- A page whose text layer holds fewer than 30 legible characters is read by OCR (a scan, or text drawn as pixels).
  When OCR finds nothing, the text layer's few words are kept.
- A page whose text layer carries digits the printed page does not show is read by OCR too: up to 8 number words
  are read back from the render, and the text layer is not trusted when 3 or more of the confident reads (and 40%
  or more of them) disagree.
- A page whose Arabic text layer is damaged (a font's broken map to Unicode, see
  :mod:`~qfpytoolbox.pdf.arabic_damage`) has its Arabic words read again by OCR; the text layer keeps its numbers
  and Latin words. Every page records the Arabic damage of the words it kept.
- Each page is rendered at 2 pixels per point, less when that would exceed the pixel cap.
- Tables go through :func:`~qfpytoolbox.pdf.tables.read_table`; charts keep their printed words (their values are
  not read); pictures keep the text read inside them.
"""

from __future__ import annotations

import dataclasses
import math
import re
from dataclasses import dataclass, field
from typing import Any

from qfpytoolbox.pdf.arabic_damage import ArabicDamage, arabic_damage, merge_reread, needs_reread
from qfpytoolbox.pdf.assembly import Element, find_units, grid_text
from qfpytoolbox.pdf.geometry import Box, join_words, words_inside
from qfpytoolbox.pdf.header_check import drawn_lines, image_rulings, stacked_tables
from qfpytoolbox.pdf.layout import Region, region_content, split_side_by_side
from qfpytoolbox.pdf.models import PdfModels
from qfpytoolbox.pdf.ocr import unreliable
from qfpytoolbox.pdf.orientation import upright_table
from qfpytoolbox.pdf.tables import read_table
from qfpytoolbox.pdf.text_layer import TextLayer
from qfpytoolbox.pdf.words import Word

__all__ = ["MIN_TEXT_CHARS", "PageContext", "PageResult", "legible_chars", "read_page", "render_scale"]

SCALE = 2.0  # pixels per point for layout and tables (144 dpi)
CHECK_SCALE = 3.0  # pixels per point for reading number words back
OCR_SCALE_ARABIC = 200 / 72  # Arabic scans read at 200 dpi
MIN_TEXT_CHARS = 30
NUMBERS_SAMPLED = 8
NO_TEXT = frozenset({"icon", "qr_code", "bar_code", "signature", "stamp", "music", "chemistry_structure"})
REREAD_REVIEW = "Arabic re-read by OCR on a page whose text layer is damaged"  # MYK-S6-22: a review says why
TEXT_LABELS = frozenset({"text", "title", "section_header", "list_item", "caption", "footnote", "formula", "code",
                         "page_header", "page_footer", "document_index", "form", "key_value_region"})  # fmt: skip
_SOURCE_LINE = re.compile(r"^\s*(?:sources?|note|lecture|champ|المصدر|المصادر)\s*:", re.IGNORECASE)
_LATIN_NUMBER = re.compile(r"[0-9]")


@dataclass
class PageContext:
    """What every page of one file shares: the upright file, its text layer, language, angles and the models."""

    path: str
    document: Any  # the open pypdfium2.PdfDocument of ``path``
    layer: TextLayer
    language: str
    page_count: int
    angles: dict[int, int]
    scripts: dict[int, str]
    models: PdfModels
    max_page_pixels: int
    file_arabic_damage: ArabicDamage = ArabicDamage()  # the text layer's, over every page read


@dataclass
class PageResult:
    """One page's description and its elements (not yet in reading order)."""

    page: int
    kind: str  # text, scanned, blank, skipped
    width_pt: float
    height_pt: float
    angle: int = 0
    script: str = ""
    words_from: str = "pdf_text"
    arabic_damage: float | None = None  # share of the kept Arabic words that cannot be whole words; None: no Arabic
    review_reasons: list[str] = field(default_factory=list)
    elements: list[Element] = field(default_factory=list)


def legible_chars(words: list[Word]) -> int:
    """Return the letters and digits of a page's words (broken glyphs do not count)."""
    return sum(1 for word in words for character in word.text if character.isalnum())


def render_scale(width: float, height: float, wanted: float, max_pixels: int) -> float:
    """Return ``wanted`` pixels per point, lowered so the render of a ``width`` x ``height`` page stays under the cap."""
    return min(wanted, math.sqrt(max_pixels / max(width * height, 1.0)))


def _render(context: PageContext, page_number: int, wanted: float) -> tuple[Any, float]:
    """Return the page rendered at ``wanted`` pixels per point (or less, under the pixel cap) and the scale used."""
    page = context.document[page_number - 1]
    width, height = page.get_size()
    scale = render_scale(width, height, wanted, context.max_page_pixels)
    return page.render(scale=scale).to_pil(), scale


def _crop(image, box: Box, scale: float, pad: float = 4.0):
    """Return the crop of a page render around a box in points."""
    return image.crop((max(0, int((box[0] - pad) * scale)), max(0, int((box[1] - pad) * scale)),
                       min(image.width, int((box[2] + pad) * scale)), min(image.height, int((box[3] + pad) * scale))))  # fmt: skip


# -- the page's words ----------------------------------------------------------------------------------------------


def digits_disagree(context: PageContext, page_number: int, words: list[Word]) -> bool:
    """Return True when the text layer's digits disagree with the printed page (read back by the Latin OCR)."""
    numbers = [word for word in words if _LATIN_NUMBER.search(word.text)]
    if len(numbers) < 3:
        return False
    sample = numbers[:: max(1, len(numbers) // NUMBERS_SAMPLED)][:NUMBERS_SAMPLED]
    image, scale = _render(context, page_number, CHECK_SCALE)
    image = image.convert("RGB")
    confident = disagree = 0
    for word, text, score in context.models.ocr("latin").read_numbers(image, sample, scale):
        if score < 0.9:
            continue
        confident += 1
        disagree += re.sub(r"\D", "", word.text) != re.sub(r"\D", "", text)
    return disagree >= 3 and disagree >= 0.4 * confident


def _ocr_words(context: PageContext, page_number: int, result: PageResult, image, scale: float) -> list[Word] | None:
    """Read a page by OCR in its own script; return its words, None when OCR found nothing."""
    script = context.scripts.get(page_number, context.language)
    engine = context.models.ocr(script)
    if script == "arabic":
        image, scale = _render(context, page_number, OCR_SCALE_ARABIC)
    words, check = engine.read_words(image, scale)
    if not words:
        return None
    result.script, result.words_from = script, "ocr"
    result.review_reasons += [f"OCR: {reason}" for reason in unreliable(check)]
    if check.get("numbers_withheld"):
        result.review_reasons.append(f"OCR: {check['numbers_withheld']} numbers withheld (the two readers disagree)")
    return words


def _page_words(context: PageContext, page_number: int, result: PageResult, image, scale: float) -> list[Word]:
    """Return the words of a page and set its kind: the text layer, or OCR for a scan or untrusted digits."""
    words = list(context.layer.words.get(page_number, []))
    if context.layer.glyph_names.get(page_number):
        result.review_reasons.append("font glyph names in the text layer decoded")
    if page_number in context.layer.fallback_pages:
        result.words_from = "pdf_text (pdfium)"
        result.review_reasons.append("text layer read with pdfium (docling-parse too slow): words may be missing")
    if legible_chars(words) < MIN_TEXT_CHARS:
        found = _ocr_words(context, page_number, result, image, scale)
        if found:
            result.kind = "scanned"
            return found
        result.kind = "text" if words else "blank"  # a short page: its few words are kept
        return words
    result.kind = "text"
    if digits_disagree(context, page_number, words):
        found = _ocr_words(context, page_number, result, image, scale)
        if found:
            result.review_reasons.append("text layer digits differ from the printed page: read by OCR")
            return found
        result.review_reasons.append("text layer digits differ from the printed page")
    return _reread_damaged_arabic(context, page_number, result, words)


def _reread_damaged_arabic(context: PageContext, page_number: int, result: PageResult, words: list[Word]) -> list[Word]:
    """Return a text page's words, its damaged Arabic words replaced by OCR's when that lowers the damage."""
    before = arabic_damage(word.text for word in words)
    if not needs_reread(before, context.file_arabic_damage):
        return words
    image, scale = _render(context, page_number, OCR_SCALE_ARABIC)
    merged = merge_reread(words, context.models.ocr("arabic").read_words(image, scale)[0])
    damaged = f"Arabic text layer damaged ({100 * before.share:.1f}% of Arabic words)"
    if arabic_damage(word.text for word in merged).share < before.share:
        result.words_from += " + ocr"
        result.review_reasons.append(f"{damaged}: Arabic words read by OCR")
        return merged
    result.review_reasons.append(f"{damaged}: OCR read it no better")
    return words


# -- regions -------------------------------------------------------------------------------------------------------


def read_page(context: PageContext, page_number: int) -> PageResult:
    """Return one page's description and elements."""
    page = context.document[page_number - 1]
    width, height = page.get_size()
    result = PageResult(
        page_number, "text", round(width, 1), round(height, 1), angle=context.angles.get(page_number, 0)
    )
    image, scale = _render(context, page_number, SCALE)
    if scale < SCALE:
        result.review_reasons.append(f"page rendered at {72 * scale:.0f} dpi to stay under the pixel limit")
    words = _page_words(context, page_number, result, image, scale)
    damage = arabic_damage(word.text for word in words)
    result.arabic_damage = round(damage.share, 4) if damage.words else None
    if result.kind == "blank":
        return result
    regions = split_side_by_side(context.models.layout_detector().detect(image, scale), words)
    from_ocr = result.words_from == "ocr"
    if not from_ocr:
        words = words + _words_of_empty_text_regions(context, regions, words, image, scale)
    used: set[int] = set()
    rulings: list[Box] | None = None
    seams: list[Box] = []
    fills: list[dict] = []
    for region in regions:
        content = region_content(region)
        if content == "table":
            if rulings is None:
                rulings, seams, fills = drawn_lines(context.path, page_number)
            for box in stacked_tables(region.box, words, fills):
                part = dataclasses.replace(region, box=box)
                result.elements.append(
                    _table_element(context, page_number, part, regions, words, image, scale, rulings, seams, from_ocr)
                )
            used.update(id(w) for w in words_inside(words, region.box, margin=1))
        elif content == "chart":
            result.elements.append(_chart_element(context, page_number, region, regions, words, image, scale, from_ocr))
            used.update(id(w) for w in words_inside(words, region.box, margin=1))
        elif content == "picture" and region.kind not in NO_TEXT:
            element = _picture_element(context, page_number, region, words, image, scale, from_ocr, used)
            if element.text.strip():
                result.elements.append(element)
    result.elements += _text_elements(page_number, regions, words, used, from_ocr, bool(result.review_reasons))
    return result


def _words_of_empty_text_regions(
    context: PageContext, regions: list[Region], words: list[Word], image, scale: float
) -> list[Word]:
    """Return OCR words for the text regions the text layer has no word in (a scan pasted into a born-digital page)."""
    found: list[Word] = []
    for region in regions:
        if region.label in TEXT_LABELS and not words_inside(words, region.box, margin=1):
            origin = (max(0.0, region.box[0]), max(0.0, region.box[1]))
            crop = _crop(image, region.box, scale, pad=0)
            found += [_from_ocr(w) for w in context.models.ocr(context.language).read_words(crop, scale, origin)[0]]
    return found


def _from_ocr(word: Word) -> Word:
    """Return an OCR word marked as such (``reread`` keeps its digits status when it has one)."""
    from dataclasses import replace  # noqa: PLC0415

    return replace(word, reread=word.reread or "ocr")


def _table_element(context: PageContext, page_number: int, region: Region, regions: list[Region], words: list[Word],
                   image, scale: float, rulings: list[Box], seams: list[Box], from_ocr: bool) -> Element:  # fmt: skip
    """Return a table region's element: read upright from the page's words, or OCR's for a table drawn as a picture."""
    table_words, extra_rulings = words, []
    if len(words_inside(words, region.box, margin=1)) < 3:
        crop = _crop(image, region.box, scale, pad=0)
        origin = (max(0.0, region.box[0]), max(0.0, region.box[1]))
        table_words = context.models.ocr(context.language).read_words(crop, scale, origin)[0]
        extra_rulings = image_rulings(crop, scale, origin)
        from_ocr = True
    table = upright_table(context.document, page_number, region.box, table_words, image, rulings + extra_rulings, seams)
    reading = read_table(context.models.table_structure(), table, scale, context.page_count, from_ocr)
    title, unit_line = _title(regions, region, words)
    return Element(
        "table_of_contents" if reading.table_of_contents else "table",
        "table",
        page_number,
        _rounded(region.box),
        text=grid_text(reading.grid),
        words_from="ocr" if from_ocr else "pdf_text",
        title=title,
        unit_line=unit_line,
        grid=reading.grid,
        merged=reading.merged,
        header_rows=reading.header_rows,
        confidence=reading.confidence,
        reasons=reading.reasons
        + ([f"table printed sideways ({table.angle} degrees), read upright"] if table.angle else []),
    )


def _chart_element(context: PageContext, page_number: int, region: Region, regions: list[Region], words: list[Word],
                   image, scale: float, from_ocr: bool) -> Element:  # fmt: skip
    """Return a chart region's element: its title and printed words (the PDF's, else OCR's); values are not read."""
    inside = words_inside(words, region.box, margin=1)
    if not inside:
        origin = (max(0.0, region.box[0]), max(0.0, region.box[1]))
        inside = context.models.ocr(context.language).read_words(_crop(image, region.box, scale, pad=0), scale, origin)[
            0
        ]
        from_ocr = True
    title, unit_line = _title(regions, region, words)
    return Element("chart", region.kind, page_number, _rounded(region.box), text=join_words(inside),
                   words_from="ocr" if from_ocr else "pdf_text", title=title, unit_line=unit_line,
                   reasons=["chart values not read: its printed words only"])  # fmt: skip


def _picture_element(context: PageContext, page_number: int, region: Region, words: list[Word], image, scale: float,
                     from_ocr: bool, used: set[int]) -> Element:  # fmt: skip
    """Return a picture region's element with the text inside it: real text when it has some, else OCR's."""
    inside = words_inside(words, region.box, margin=1)
    element = Element("picture", region.kind, page_number, _rounded(region.box))
    if len(inside) >= 3:
        element.text, element.words_from = join_words(inside), "ocr" if from_ocr else "pdf_text"
        used.update(id(w) for w in inside)
        return element
    text, check = context.models.ocr(context.language).read_text(_crop(image, region.box, scale))
    element.text, element.words_from = text, "ocr"
    element.reasons = [f"OCR: {reason}" for reason in unreliable(check)] if text.strip() else []
    element.in_review = bool(element.reasons)
    return element


def _text_elements(page_number: int, regions: list[Region], words: list[Word], used: set[int], from_ocr: bool,
                   doubtful: bool) -> list[Element]:  # fmt: skip
    """Return the text blocks: each text region's unused words, then the words outside every region."""
    elements = []
    for region in regions:
        if region.label not in TEXT_LABELS:
            continue
        inside = [w for w in words_inside(words, region.box, margin=1) if id(w) not in used]
        if inside:
            ocr = from_ocr or any(w.reread for w in inside)
            review = ocr and doubtful
            elements.append(Element("text", region.label, page_number, _rounded(region.box), text=join_words(inside),
                                    words_from="ocr" if ocr else "pdf_text", in_review=review,
                                    reasons=[REREAD_REVIEW] if review else []))  # fmt: skip
            used.update(id(w) for w in inside)
    left = [w for w in words if id(w) not in used]
    if left:
        elements.append(Element("text", "text", page_number, None, text=join_words(left),
                                words_from="ocr" if from_ocr else "pdf_text", in_review=from_ocr and doubtful,
                                reasons=["outside the detected regions"]
                                + ([REREAD_REVIEW] if from_ocr and doubtful else [])))  # fmt: skip
    return elements


def _rounded(box: Box) -> Box:
    """Return a box rounded to a tenth of a point."""
    return tuple(round(value, 1) for value in box)


# -- titles --------------------------------------------------------------------------------------------------------


def _unit_only(text: str) -> bool:
    """Return True when a line is nothing but a unit (``(en %)``, ``(بالدرهم)``)."""
    unit = find_units(text)
    return bool(unit) and sum(ch.isalpha() for ch in text.replace(unit, " ", 1)) < 3


def _caption_near(regions: list[Region], region: Region, words: list[Word], below: bool = True,
                  exclude: tuple = ()) -> tuple[Region | None, str]:  # fmt: skip
    """Return the caption or heading nearest a region and its text.

    A caption above or below within 40 points first, else the nearest heading or short text line above; never a
    ``Source:`` line, a paragraph, or a heading below.
    """
    best = None
    for other in regions:
        if other is region or other in exclude or other.label not in ("caption", "section_header", "title", "text"):
            continue
        if min(other.box[2], region.box[2]) - max(other.box[0], region.box[0]) <= 0:
            continue
        above = other.box[3] <= region.box[1] + 2
        gap = region.box[1] - other.box[3] if above else other.box[1] - region.box[3]
        if not -2 <= gap <= 40 or (not above and (not below or other.label != "caption")):
            continue
        text = join_words(words_inside(words, other.box, margin=1))
        if not text.strip() or _SOURCE_LINE.match(text) or (other.label == "text" and len(text) > 200):
            continue
        rank = (other.label != "caption", not above, gap)
        if best is None or rank < best[0]:
            best = (rank, other, text)
    return (best[1], best[2]) if best else (None, "")


def _title(regions: list[Region], region: Region, words: list[Word]) -> tuple[str, str]:
    """Return a table's or chart's title and its unit line; a line holding only a unit is kept apart from the title."""
    found, text = _caption_near(regions, region, words)
    if found is None or not _unit_only(text):
        return text, ""
    _, title = _caption_near(regions, found, words, below=False, exclude=(region,))
    return title, text
