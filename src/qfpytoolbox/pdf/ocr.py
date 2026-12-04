"""OCR for pages and regions without a usable text layer, with RapidOCR (PP-OCR models on ONNX Runtime).

The words come back as :class:`~qfpytoolbox.pdf.words.Word` in PDF points, so they are placed exactly as a text
layer's words are. Arabic needs one more step: its recogniser drops the digits printed inside Arabic lines, so the
stretches of ink no word covers are read again by the Latin recogniser and by a second, differently built reader
(EasyOCR); a number is kept only when both agree at 0.9 or more, otherwise the text says ``[unreadable]`` there.
A number is never guessed.

:func:`unreliable` gives the reasons not to trust a reading (low confidence, lines that seem missing);
:meth:`OcrEngine.read_numbers` reads word crops back for the text-layer number check.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any

from qfpytoolbox.pdf.words import Word, make_word

__all__ = ["DIGITS_TRUSTED", "EMPTY_CHECK", "WITHHELD", "OcrEngine", "unreliable"]

EMPTY_CHECK = {"lines": 0, "mean_score": 0.0, "low_lines": 1.0, "uncovered_ink": 1.0}
DIGITS_TRUSTED = 0.9
WITHHELD = "[unreadable]"
_RIGHT_TO_LEFT = ("֐", "ࣿ")


def unreliable(check: dict) -> list[str]:
    """Return the reasons not to trust an OCR reading: low confidence, or lines that seem missing ([] if none)."""
    reasons = []
    if check["mean_score"] < 0.85 or check["low_lines"] > 0.2:
        reasons.append("low confidence")
    if check["uncovered_ink"] > 0.10:
        reasons.append("lines seem missing")
    return reasons


class OcrEngine:
    """RapidOCR for one script (``latin`` or ``arabic``); the Arabic engine re-reads its dropped digits."""

    def __init__(self, script: str, threads: int, digits_reader: OcrEngine | None = None) -> None:
        """Load RapidOCR for one script, without the line-direction classifier."""
        from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR  # noqa: PLC0415

        params: dict[str, Any] = {}
        if script == "arabic":  # the default recogniser has no Arabic; the Arabic one is PP-OCRv5 mobile
            params = {"Rec.lang_type": LangRec.ARABIC, "Rec.ocr_version": OCRVersion.PPOCRV5}
            params["Rec.model_type"] = ModelType.MOBILE
        # No line-direction classifier: it turns upright lines upside down. Turned pages are set upright before.
        params["Global.use_cls"] = False
        params["Global.log_level"] = "error"
        params["EngineConfig.onnxruntime.intra_op_num_threads"] = threads
        self.engine = RapidOCR(params=params)
        self.script = script
        self.digits_reader = digits_reader
        self._second_reader: _NumberChecker | None = None

    # -- whole images ------------------------------------------------------------------------------------------

    def run(self, image) -> dict:
        """Return one OCR run of an image as plain data: line boxes, texts, scores, word results and its check."""
        import numpy  # noqa: PLC0415

        result = self.engine(
            numpy.asarray(image.convert("RGB")), use_det=True, use_cls=False, use_rec=True, return_word_box=True
        )
        if result is None or result.txts is None:
            return {"boxes": [], "txts": [], "scores": [], "word_results": None, "check": dict(EMPTY_CHECK)}
        scores = [float(score) for score in result.scores]
        boxes = [[[float(x), float(y)] for x, y in box] for box in result.boxes]
        word_results = None
        if result.word_results is not None:
            word_results = [
                [[str(text), float(score), [[float(x), float(y)] for x, y in box]] for text, score, box in _items(line)]
                for line in result.word_results
            ]
        check = {
            "lines": len(scores),
            "mean_score": round(sum(scores) / len(scores), 4),
            "low_lines": round(sum(score < 0.7 for score in scores) / len(scores), 4),
            "uncovered_ink": round(_uncovered_ink(image, boxes), 4),
        }
        return {"boxes": boxes, "txts": [str(t) for t in result.txts], "scores": scores, "word_results": word_results,
                "check": check}  # fmt: skip

    def read_text(self, image) -> tuple[str, dict]:
        """Return an image's text, one line per printed line top to bottom, and the reading's check."""
        run = self.run(image)
        return text_of_run(run), dict(run["check"])

    def read_words(self, image, scale: float, origin: tuple[float, float] = (0.0, 0.0)) -> tuple[list[Word], dict]:
        """Return the words of an image rendered at ``scale`` pixels per point whose top-left corner is ``origin``
        on the page, in PDF points, and the reading's check (Arabic numbers read back, or withheld)."""
        run = self.run(image)
        if not run["txts"] or run["word_results"] is None:
            return [], dict(EMPTY_CHECK)
        check = dict(run["check"])
        lines = [(box, _items(line)) for box, line in zip(run["boxes"], run["word_results"], strict=False)]
        gaps = self._numbers_in_gaps(image, lines) if self.script == "arabic" else {}
        if self.script == "arabic":
            check["numbers_reread"] = sum(status == "digits_pass" for v in gaps.values() for _, _, status in v)
            check["numbers_withheld"] = sum(status == "withheld" for v in gaps.values() for _, _, status in v)
        words = []
        for index, (_, items) in enumerate(lines):
            for x0, x1, text, ys, reread in self._line_words(items, gaps.get(index, [])):
                word = make_word(text, origin[0] + x0 / scale, origin[1] + min(ys) / scale,
                                 origin[0] + x1 / scale, origin[1] + max(ys) / scale)  # fmt: skip
                words.append(dataclasses.replace(word, reread=reread) if reread else word)
        return words, check

    def _line_words(self, items: list, gap_numbers: list) -> list[tuple]:
        """Return one line's words as ``(x0, x1, text, ys, reread)``, in reading order for Arabic."""
        line = []
        for text, _, box in items:
            if text.strip():
                xs = [point[0] for point in box]
                line.append((min(xs), max(xs), logical_order(text), [point[1] for point in box], ""))
        for text, (x0, y0, x1, y1), status in gap_numbers:
            line.append((x0, x1, text, [y0, y1], status))
        return _arabic_reading_order(line) if self.script == "arabic" else line

    # -- line crops ----------------------------------------------------------------------------------------------

    def detect_line_boxes(self, image) -> list[list[tuple[float, float]]]:
        """Return the boxes of the text lines found in an image (detection only)."""
        import numpy  # noqa: PLC0415

        result = self.engine(numpy.asarray(image.convert("RGB")), use_det=True, use_cls=False, use_rec=False)
        if result is None or result.boxes is None:
            return []
        return [[(float(x), float(y)) for x, y in box] for box in result.boxes]

    def recognise(self, crop) -> tuple[str, float]:
        """Return the text of a crop holding one line (recognition only) and its mean score."""
        import numpy  # noqa: PLC0415

        result = self.engine(numpy.asarray(crop.convert("RGB")), use_det=False, use_cls=False, use_rec=True)
        if result is None or not result.txts:
            return "", 0.0
        scores = [float(score) for score in result.scores]
        return " ".join(result.txts), sum(scores) / len(scores)

    def read_numbers(self, image, words: list[Word], scale: float) -> list[tuple[Word, str, float]]:
        """Return each number word read back from the page image: ``(word, text read, score)``."""
        out = []
        for word in words:
            pad = 1.5
            box = (int((word.x0 - pad) * scale), int((word.top - pad) * scale),
                   int((word.x1 + pad) * scale), int((word.bottom + pad) * scale))  # fmt: skip
            if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                continue
            text, score = self.recognise(image.crop(box))
            out.append((word, text, score))
        return out

    # -- Arabic digits -------------------------------------------------------------------------------------------

    def _numbers_in_gaps(self, image, lines: list) -> dict[int, list[tuple[str, tuple, str]]]:
        """Read back the numbers the Arabic recogniser dropped: ``{line index: [(text, box px, status)]}``."""
        import numpy  # noqa: PLC0415

        rgb, grey = numpy.asarray(image.convert("RGB")), numpy.asarray(image.convert("L"))
        found = []  # (line, text, score, box)
        for index, (box, items) in enumerate(lines):
            for crop_box in _uncovered_runs(grey, box, items):
                c0, y0, c1, y1 = crop_box
                result = self.digits_reader.engine(rgb[y0:y1, c0:c1], use_det=False, use_cls=False, use_rec=True)
                if result is None or not result.txts:
                    continue
                text = "".join(result.txts).replace(" ", "")
                if re.fullmatch(r"[\d%.,()\-+/:]+", text) and re.search(r"\d", text):
                    found.append((index, text, float(result.scores[0]), crop_box))
        if not found:
            return {}
        if self._second_reader is None:
            self._second_reader = _NumberChecker()
        second = self._second_reader.read(grey, [crop_box for _, _, _, crop_box in found])
        out: dict[int, list] = {}
        for (index, text, score, (c0, y0, c1, y1)), (other, other_score) in zip(found, second, strict=False):
            parts = _without_waw(text)
            agree = _number_tokens(parts) == _number_tokens(_without_waw(other))
            if agree and min(score, other_score) >= DIGITS_TRUSTED:
                width = (c1 - c0) / len(parts)
                for j, part in enumerate(parts):
                    out.setdefault(index, []).append(
                        (part, (c0 + j * width, y0, c0 + (j + 1) * width, y1), "digits_pass")
                    )
            else:
                out.setdefault(index, []).append((WITHHELD, (c0, y0, c1, y1), "withheld"))
        return out


class _NumberChecker:
    """EasyOCR's English recogniser, digits and number signs only: a second reader built differently from
    RapidOCR (CRNN in PyTorch against PP-OCR on ONNX Runtime), so the two rarely make the same mistake."""

    ALLOWED = "0123456789%.,()-+/:"

    def __init__(self) -> None:
        """Load EasyOCR's English recogniser on CPU, without its detector."""
        import easyocr  # noqa: PLC0415

        self.reader = easyocr.Reader(["en"], gpu=False, detector=False, verbose=False)

    def read(self, grey, boxes: list[tuple]) -> list[tuple[str, float]]:
        """Return ``(text, confidence)`` for each box ``(x0, y0, x1, y1)`` of the grey image, in order."""
        horizontal = [[int(x0), int(x1), int(y0), int(y1)] for x0, y0, x1, y1 in boxes]
        results = self.reader.recognize(
            grey, horizontal_list=horizontal, free_list=[], detail=1, paragraph=False, allowlist=self.ALLOWED
        )
        by_corner = {(int(r[0][0][0]), int(r[0][0][1])): (r[1].replace(" ", ""), float(r[2])) for r in results}
        return [by_corner.get((int(x0), int(y0)), ("", 0.0)) for x0, y0, _, _ in boxes]


def text_of_run(run: dict) -> str:
    """Return a run's text: one line per printed line, top to bottom, words left to right."""
    if not run["txts"]:
        return ""
    items = sorted(
        (min(p[1] for p in box), min(p[0] for p in box), max(p[1] for p in box) - min(p[1] for p in box), text)
        for box, text in zip(run["boxes"], run["txts"], strict=False)
    )
    lines: list[list] = []
    for top, left, height, text in items:
        if lines and abs(top - lines[-1][0]) < 0.5 * max(height, 1):
            lines[-1][1].append((left, text))
        else:
            lines.append([top, [(left, text)]])
    return "\n".join(" ".join(text for _, text in sorted(line)) for _, line in lines)


def _uncovered_runs(grey, box: list, items: list) -> list[tuple[int, int, int, int]]:
    """Return the crops ``(x0, y0, x1, y1)`` of a line's ink stretches no word box covers, long enough for a number."""
    import numpy  # noqa: PLC0415

    xs, ys = [p[0] for p in box], [p[1] for p in box]
    x0, x1 = max(0, int(min(xs))), min(grey.shape[1], int(max(xs)) + 1)
    y0, y1 = max(0, int(min(ys))), min(grey.shape[0], int(max(ys)) + 1)
    crop = grey[y0:y1, x0:x1]
    if crop.size == 0:
        return []
    height = y1 - y0
    covered = numpy.zeros(x1 - x0, bool)
    for _, _, word_box in items:
        word_xs = [p[0] for p in word_box]
        covered[max(0, int(min(word_xs)) - x0 - 2) : max(0, int(max(word_xs)) - x0 + 3)] = True
    ink = (crop < min(160, (int(crop.min()) + int(numpy.median(crop))) // 2)).sum(axis=0) >= 2
    runs, start, last = [], None, None
    for index in numpy.flatnonzero(ink & ~covered):
        if start is None:
            start = index
        elif index - last > 0.5 * height or covered[last:index].any():
            runs.append((start, last))
            start = index
        last = index
    if start is not None:
        runs.append((start, last))
    pad = int(0.25 * height)
    return [
        (max(0, x0 + a - pad), y0, min(grey.shape[1], x0 + b + 1 + pad), y1)
        for a, b in runs
        if b - a + 1 >= 0.35 * height
    ]


def _number_tokens(parts: list[str]) -> list[str]:
    """Return the numbers in a list of texts."""
    return [number for part in parts for number in re.findall(r"\d+(?:[.,]\d+)*", part)]


def _items(line: Any) -> list:
    """Return a RapidOCR line's ``(word, score, box)`` entries; some lines come as one flat entry, some empty."""
    items = [line] if line and isinstance(line[0], str) else (line or [])
    return [item for item in items if isinstance(item, (tuple, list)) and len(item) == 3]


def _without_waw(text: str) -> list[str]:
    """Drop the conjunction و read as a 9 before a number, and split two years read as one; return the parts."""
    text = re.sub(r"^9(?=[(%.])", "", text)
    years = re.fullmatch(r"((?:19|20)\d\d)9?((?:19|20)\d\d)", text)
    return list(years.groups()) if years else [text]


def _arabic_reading_order(line: list[tuple]) -> list[tuple]:
    """Return an Arabic line's words right to left, a run of Latin words kept left to right inside it."""
    out, run = [], []
    for word in sorted(line, key=lambda w: -w[0]):
        if re.search(r"[A-Za-zÀ-ÿ]", word[2]):
            run.append(word)
            continue
        out += run[::-1] + [word]
        run = []
    return out + run[::-1]


def logical_order(word: str) -> str:
    """Return a right-to-left word's letters in logical order (RapidOCR gives them in visual order)."""
    if not any(_RIGHT_TO_LEFT[0] <= character <= _RIGHT_TO_LEFT[1] for character in word):
        return word
    from bidi.algorithm import get_display  # noqa: PLC0415

    return get_display(word, base_dir="R")


def _uncovered_ink(image, boxes: list, width: int = 800) -> float:
    """Return the share of letter-like ink outside every box found: high when whole lines were skipped."""
    import numpy  # noqa: PLC0415

    ratio = min(1.0, width / image.width)
    small = image.convert("L").resize((max(1, int(image.width * ratio)), max(1, int(image.height * ratio))))
    ink = numpy.asarray(small) < 128
    height, width_px = ink.shape
    covered = numpy.zeros_like(ink)
    for box in boxes:
        xs, ys = [p[0] * ratio for p in box], [p[1] * ratio for p in box]
        covered[max(0, int(min(ys)) - 2) : int(max(ys)) + 3, max(0, int(min(xs)) - 2) : int(max(xs)) + 3] = True
    letter_ink = outside = 0
    for pixels in _connected_shapes(ink):
        ys, xs = [p[0] for p in pixels], [p[1] for p in pixels]
        tall, wide = max(ys) - min(ys) + 1, max(xs) - min(xs) + 1
        if len(pixels) >= 4 and 3 <= tall <= 0.08 * height and wide <= 0.3 * width_px:
            letter_ink += len(pixels)
            outside += sum(1 for y, x in pixels if not covered[y, x])
    return outside / letter_ink if letter_ink else 0.0


def _connected_shapes(ink):
    """Yield the pixel lists of the 4-connected dark shapes of a boolean image."""
    import numpy  # noqa: PLC0415

    height, width = ink.shape
    seen = numpy.zeros_like(ink)
    for y0, x0 in zip(*numpy.nonzero(ink), strict=False):
        if seen[y0, x0]:
            continue
        stack, pixels = [(y0, x0)], []
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < height and 0 <= nx < width and ink[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        yield pixels
