"""Regions of a page: where its text blocks, tables, charts and pictures are.

Docling's layout model (Heron, an RT-DETRv2 detector, or Egret) finds the regions; Docling's figure classifier
(an EfficientNet) says what each picture is (bar chart, photograph, a table pasted as an image...). Boxes are in PDF
points, top-left origin, like the words.

The layout model can run elsewhere (another program, a card this process does not see): a ``LayoutRunner`` is given
the model's input pixels and answers its detections; its weights are then not loaded here.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from qfpytoolbox.pdf.geometry import Box, box_overlap_area, group_lines, split_phrases, words_inside
from qfpytoolbox.pdf.models import PinnedModel
from qfpytoolbox.pdf.words import Word

__all__ = ["CHART_KINDS", "LayoutDetector", "LayoutRunner", "Region", "merge_duplicates", "region_content",
           "split_side_by_side"]  # fmt: skip

CHART_KINDS = frozenset({"bar_chart", "line_chart", "pie_chart", "scatter_plot", "box_plot"})
_VALUE = re.compile(r"^[-+−–(]?\d[\d\s.,]*\)?%?$")
_YEAR = re.compile(r"^(19|20)\d\d\*?$")


@dataclass
class Region:
    """A detected region: its layout label, box in points, score, and for pictures the classifier's kind."""

    label: str
    box: Box
    score: float
    kind: str = ""


def _area(box: Sequence[float]) -> float:
    """Return a box's area, never zero."""
    return max((box[2] - box[0]) * (box[3] - box[1]), 1e-6)


class LayoutRunner(Protocol):
    """Runs the layout model in place of this process: the same model, exported.

    Called with the model's input, a uint8 array ``(3, height, width)`` (RGB, already resized), it returns an array
    of one row a detection: label number, score, then left, top, right, bottom as shares of the image (0 to 1).
    ``name`` says what ran the model; it is recorded in the result's pipeline, and in the cache's key.
    """

    name: str

    def __call__(self, pixels: Any) -> Any:
        """Return the detections of one page."""


class LayoutDetector:
    """Find a page's regions from its render: ``detect(image, scale)``."""

    def __init__(self, layout: PinnedModel, figures: PinnedModel, device: str, threshold: float = 0.5,
                 runner: LayoutRunner | None = None) -> None:  # fmt: skip
        """Load the layout model (not with a ``runner``) and the figure classifier at their pinned revisions."""
        import torch  # noqa: PLC0415
        from transformers import (  # noqa: PLC0415
            AutoConfig,
            AutoImageProcessor,
            AutoModelForImageClassification,
            AutoModelForObjectDetection,
        )

        self.torch, self.device, self.threshold, self.runner = torch, device, threshold, runner
        self.processor = AutoImageProcessor.from_pretrained(layout.name, revision=layout.revision)
        if runner is None:
            self.model = AutoModelForObjectDetection.from_pretrained(layout.name, revision=layout.revision)
            self.model = self.model.to(device).eval()
            self.labels = self.model.config.id2label
        else:
            self.labels = AutoConfig.from_pretrained(layout.name, revision=layout.revision).id2label
        self.figure_processor = AutoImageProcessor.from_pretrained(figures.name, revision=figures.revision)
        self.figures = AutoModelForImageClassification.from_pretrained(figures.name, revision=figures.revision)
        self.figures = self.figures.to(device).eval()

    def detect(self, image, scale: float) -> list[Region]:
        """Return the regions of a page rendered at ``scale`` pixels per point, top to bottom."""
        image = image.convert("RGB")
        found = self._detections(image) if self.runner is None else self._detections_elsewhere(image)
        regions = [
            Region(self.labels[label], tuple(value / scale for value in box), score) for label, box, score in found
        ]
        regions = _drop_nested(regions)
        for region in regions:
            if region.label == "picture":
                region.kind = self.classify(image.crop(tuple(int(value * scale) for value in region.box)))
        return sorted(merge_duplicates(regions), key=lambda region: (region.box[1], region.box[0]))

    def _detections(self, image) -> list[tuple[int, list[float], float]]:
        """Return the layout model's detections over the threshold: label number, box in pixels, score."""
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        found = self.processor.post_process_object_detection(
            outputs, threshold=self.threshold, target_sizes=[(image.height, image.width)]
        )[0]
        return list(zip(found["labels"].tolist(), found["boxes"].tolist(), found["scores"].tolist(), strict=False))

    def _detections_elsewhere(self, image) -> list[tuple[int, list[float], float]]:
        """Return the same from the runner, which scales the pixels itself (an exported model takes 0 to 255)."""
        pixels = self.processor(images=image, return_tensors="np", do_rescale=False)["pixel_values"][0]
        rows = self.runner(pixels.round().clip(0, 255).astype("uint8")).tolist()
        size = (image.width, image.height, image.width, image.height)
        return [
            (int(label), [share * side for share, side in zip(box, size, strict=True)], score)
            for label, score, *box in rows
            if score > self.threshold
        ]

    def classify(self, crop) -> str:
        """Return the figure classifier's label for a picture crop."""
        inputs = self.figure_processor(images=crop.convert("RGB"), return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            logits = self.figures(**inputs).logits
        return self.figures.config.id2label[int(logits.argmax(-1))]


def _drop_nested(regions: list[Region]) -> list[Region]:
    """Of two regions of the same label where one lies mostly inside the other, keep the higher score."""
    kept: list[Region] = []
    for region in sorted(regions, key=lambda r: -r.score):
        area = _area(region.box)
        if not any(k.label == region.label and box_overlap_area(region.box, k.box) > 0.7 * area for k in kept):
            kept.append(region)
    return kept


def region_content(region: Region) -> str:
    """Return what a region holds: ``table`` (a picture classified as a table too), ``chart``, ``picture`` or its label."""
    if region.label == "table" or (region.label == "picture" and region.kind == "table"):
        return "table"
    if region.label == "picture":
        return "chart" if region.kind in CHART_KINDS else "picture"
    return region.label


def merge_duplicates(regions: list[Region]) -> list[Region]:
    """Read each table, chart or picture once.

    Two regions holding the same kind of content over about the same box (70% of the larger one) become one, the
    union of both boxes; the detector's ``table`` label wins over a picture classified as a table. A picture
    enclosing two or more tables or charts that fill 40% of it is a panel around them: dropped, its parts kept.
    """
    kept: list[Region] = []
    for region in sorted(regions, key=lambda r: -r.score):
        content = region_content(region)
        twin = next(
            (
                k
                for k in kept
                if region_content(k) == content
                and content in ("table", "chart", "picture")
                and box_overlap_area(region.box, k.box) >= 0.7 * max(_area(region.box), _area(k.box))
            ),
            None,
        )
        if twin is None:
            kept.append(region)
            continue
        twin.box = (
            min(twin.box[0], region.box[0]),
            min(twin.box[1], region.box[1]),
            max(twin.box[2], region.box[2]),
            max(twin.box[3], region.box[3]),
        )
        if twin.label != "table" and region.label == "table":
            twin.label, twin.kind = "table", ""
    return [region for region in kept if not _is_panel(region, kept)]


def _is_panel(region: Region, regions: list[Region]) -> bool:
    """Return True when a picture region only frames two or more tables or charts."""
    if region.label != "picture":
        return False
    parts = [
        other
        for other in regions
        if other is not region
        and region_content(other) in ("table", "chart")
        and box_overlap_area(other.box, region.box) >= 0.9 * _area(other.box)
    ]
    return len(parts) >= 2 and sum(_area(part.box) for part in parts) >= 0.4 * _area(region.box)


def split_side_by_side(regions: list[Region], words: list[Word]) -> list[Region]:
    """Split each table region that holds two tables printed side by side (assets | liabilities) in two.

    The cut is a vertical gutter no word crosses; each side must have three rows or more carrying both a label and
    numbers, and both sides must repeat the same header. One table cut down the middle has different headers on
    each side, so it is never split. Applied again on each part (three tables side by side).
    """
    out: list[Region] = []
    for region in regions:
        out.extend(_split_region(region, words) if region_content(region) == "table" else [region])
    return out


def _phrases_by_line(words: list[Word]) -> list[tuple[int, list[Word]]]:
    """Return the phrases of the words with the index of their line."""
    lines = group_lines(sorted(words, key=lambda w: (w.centre[1], w.x0)))
    return [(index, phrase) for index, line in enumerate(lines) for phrase in split_phrases(line)]


def _gutters(phrases: list[tuple[int, list[Word]]], height: float) -> list[tuple[float, float]]:
    """Return the vertical gaps no phrase crosses, as ``(width, x)``, wide enough to separate two tables."""
    spans = sorted((min(w.x0 for w in phrase), max(w.x1 for w in phrase)) for _, phrase in phrases)
    gutters, right = [], None
    for left, end in spans:
        if right is not None and left - right >= max(8.0, 1.5 * height):
            gutters.append((left - right, (left + right) / 2))
        right = end if right is None else max(right, end)
    return gutters


def _rows_with_label_and_numbers(side: list[tuple[int, list[Word]]]) -> list[int]:
    """Return the line indices holding both a label phrase and a number phrase (years do not count)."""
    kinds: dict[int, set[str]] = {}
    for index, phrase in side:
        text = " ".join(word.text for word in phrase)
        numeric = all(_VALUE.match(word.text) or not word.text.strip("-–—") for word in phrase)
        year = all(_YEAR.match(word.text) for word in phrase)
        if year:
            kind = "year"
        elif numeric:
            kind = "number"
        else:
            kind = "label" if any(character.isalpha() for character in text) else ""
        kinds.setdefault(index, set()).add(kind)
    return sorted(index for index, found in kinds.items() if {"number", "label"} <= found)


def _split_region(region: Region, words: list[Word]) -> list[Region]:
    """Return the region cut at the widest gutter separating two tables with the same header, else the region."""
    x0, y0, x1, y1 = region.box
    inside = words_inside(words, region.box)
    if len(inside) < 20:
        return [region]
    height = sorted(word.height for word in inside)[len(inside) // 2]
    phrases = _phrases_by_line(inside)
    for _, cut in sorted(_gutters(phrases, height), reverse=True):
        left = [(n, p) for n, p in phrases if max(w.x1 for w in p) <= cut]
        right = [(n, p) for n, p in phrases if min(w.x0 for w in p) >= cut]
        left_rows, right_rows = _rows_with_label_and_numbers(left), _rows_with_label_and_numbers(right)
        if len(left_rows) < 3 or len(right_rows) < 3:
            continue
        left_head = {w.text.lower() for n, p in left if n < left_rows[0] for w in p}
        right_head = {w.text.lower() for n, p in right if n < right_rows[0] for w in p}
        if left_head and right_head and len(left_head & right_head) >= 0.5 * len(left_head | right_head):
            first = Region(region.label, (x0, y0, cut, y1), region.score, region.kind)
            second = Region(region.label, (cut, y0, x1, y1), region.score, region.kind)
            return _split_region(first, words) + _split_region(second, words)
    return [region]
