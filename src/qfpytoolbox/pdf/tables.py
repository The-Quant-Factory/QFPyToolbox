"""Tables: structure from Microsoft's Table Transformer, cell text from the PDF's own words, then three checks.

1. Self-check: every number printed in the table's region must land in a cell (none lost, none merged).
2. Header check: merged header cells must agree with the page's ruling lines and where the header words sit.
3. Row labels: labels wrapped over several lines are put back on their rows, and must pass their own checks.

The confidence (``high``, ``medium``, ``low``) and its reasons come from those checks. A header of two levels or
more is never ``high``: no second model checks it. A table of contents is recognised and given no confidence (it
holds no values).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from qfpytoolbox.pdf.arabic_damage import is_damaged_arabic_word
from qfpytoolbox.pdf.geometry import line_tokens, words_inside
from qfpytoolbox.pdf.grid import Grid, Merge, Placement, place_words
from qfpytoolbox.pdf.header_check import HeaderCheck, check_header, header_rows
from qfpytoolbox.pdf.labels import LabelReport, regroup_labels
from qfpytoolbox.pdf.lattice import read_lattice
from qfpytoolbox.pdf.models import PinnedModel
from qfpytoolbox.pdf.ocr import WITHHELD
from qfpytoolbox.pdf.orientation import UprightTable

__all__ = ["TableReading", "TableStructureModel", "is_table_of_contents", "placed_share", "read_table"]

_NUMBER = re.compile(r"^\*?[-+]?\(?\d+(?:[.,]\d+)*\)?$")
_ENTRY_NUMBER = re.compile(r"^(?:[^\d\s]{1,12}\s+)?(\d{1,4})$")  # '89', '01', 'PARTIE 2', 'Chapitre 3'
_LEVELS = ("low", "medium", "high")


class TableStructureModel:
    """Table Transformer (structure recognition v1.1): row, column and spanning-cell boxes of a table image."""

    def __init__(self, model: PinnedModel, device: str, threshold: float = 0.5) -> None:
        """Load Table Transformer at its pinned revision."""
        import torch  # noqa: PLC0415
        from transformers import (  # noqa: PLC0415
            AutoImageProcessor,
            TableTransformerConfig,
            TableTransformerForObjectDetection,
        )

        self.torch, self.device, self.threshold = torch, device, threshold
        self.processor = AutoImageProcessor.from_pretrained(model.name, revision=model.revision)
        # The hub config stores dilation=null, which recent transformers reject; the model was trained without it.
        values, _ = TableTransformerConfig.get_config_dict(model.name, revision=model.revision)
        config = TableTransformerConfig(**{**values, "dilation": bool(values.get("dilation"))})
        self.model = TableTransformerForObjectDetection.from_pretrained(
            model.name, revision=model.revision, config=config
        )
        self.model = self.model.to(device).eval()

    def structure(self, table: UprightTable, scale: float, padding: float = 8.0) -> Placement:
        """Return the grid of an upright table rendered at ``scale`` pixels per point, filled with its words, with its
        merged cells and the words placed in no cell or in two (:func:`~qfpytoolbox.pdf.grid.place_words`)."""
        left, top, right, bottom = table.box
        image = table.image
        crop_box = (max(0, (left - padding) * scale), max(0, (top - padding) * scale),
                    min(image.width, (right + padding) * scale), min(image.height, (bottom + padding) * scale))  # fmt: skip
        crop = image.crop(crop_box).convert("RGB")
        ratio = 1000 / max(crop.size)  # the authors' inference resizes the longest side to 1000 px
        resized = crop.resize((max(1, round(crop.width * ratio)), max(1, round(crop.height * ratio))))
        inputs = self.processor(images=resized, do_resize=False, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        found = self.processor.post_process_object_detection(
            outputs, threshold=self.threshold, target_sizes=[(crop.height, crop.width)]
        )[0]
        boxes: dict[str, list] = {}
        for label, box in zip(found["labels"].tolist(), found["boxes"].tolist(), strict=False):
            points = (crop_box[0] / scale + box[0] / scale, crop_box[1] / scale + box[1] / scale,
                      crop_box[0] / scale + box[2] / scale, crop_box[1] / scale + box[3] / scale)  # fmt: skip
            boxes.setdefault(self.model.config.id2label[label], []).append(points)
        rows = _drop_overlapping(boxes.get("table row", []), axis=1)
        columns = _drop_overlapping(boxes.get("table column", []), axis=0)
        if not rows or not columns:
            return Placement([])
        inside = words_inside(table.words, table.box, margin=padding)
        spans = boxes.get("table spanning cell", [])
        return place_words(rows, columns, spans, inside, table.rulings or [], table.seams or [])


def _drop_overlapping(boxes: list, axis: int) -> list:
    """Return rows (axis 1) or columns (axis 0) without those mostly overlapping a kept one."""
    kept: list = []
    for box in sorted(boxes, key=lambda b: b[axis]):
        if kept:
            last = kept[-1]
            overlap = min(last[axis + 2], box[axis + 2]) - max(last[axis], box[axis])
            if overlap > 0.5 * min(last[axis + 2] - last[axis], box[axis + 2] - box[axis]):
                continue
        kept.append(box)
    return kept


def _number(text: str) -> str | None:
    """Return a cell's number for the self-check (spaces and a unit ``%`` ignored), None when it is not a number."""
    value = re.sub(r"\s+", "", str(text or "")).replace("−", "-").rstrip("%")
    return value if value and _NUMBER.match(value) else None


def placed_share(grid: Grid, tokens: list[str]) -> float | None:
    """Return the share of the region's printed numbers found in the grid's cells; None when it prints none.

    A number also counts as placed when it is a word of a text cell (``in the last 12 months``).
    """
    printed = Counter(value for value in map(_number, tokens) if value)
    if not printed:
        return None
    if not grid:
        return 0.0
    cells: Counter = Counter()
    for row in grid:
        for cell in row:
            whole = _number(cell)
            cells.update([whole] if whole else [value for value in map(_number, str(cell).split()) if value])
    return round(sum((printed & cells).values()) / sum(printed.values()), 3)


def is_table_of_contents(grid: Grid, page_count: int) -> bool:
    """Return True when a table is a table of contents.

    At most 3 columns and 4 rows or more, an edge column of entry numbers (none beyond the page count, mostly
    increasing within each part) and a column of headings.
    """
    rows = [row for row in grid if any(cell.strip() for cell in row)]
    if len(rows) < 4 or not 2 <= len(rows[0]) <= 3:
        return False
    columns = [[row[k].strip() for row in rows if k < len(row) and row[k].strip()] for k in range(len(rows[0]))]
    for k in (0, len(columns) - 1):
        found = [match for match in map(_ENTRY_NUMBER.match, columns[k]) if match]
        if (
            len(columns[k]) < 4
            or len(found) < 0.8 * len(columns[k])
            or max(int(m.group(1)) for m in found) > page_count
        ):
            continue
        if not _mostly_increasing(found):
            continue
        headings = [cell for j, column in enumerate(columns) if j != k for cell in column]
        if headings and sum(sum(ch.isalpha() for ch in cell) >= 3 for cell in headings) >= 0.8 * len(headings):
            return True
    return False


def _mostly_increasing(found: list[re.Match]) -> bool:
    """Return True when entry numbers mostly increase; plain numbers may restart after a part number (``PARTIE 2``)."""
    pairs, previous = [], {}
    for match in found:
        part = match.group(0) != match.group(1)
        if not part and previous.get(True) is not None and previous.get("after_part"):
            previous[False] = None
        if previous.get(part) is not None:
            pairs.append(int(match.group(1)) >= previous[part])
        previous[part], previous["after_part"] = int(match.group(1)), part
    return sum(pairs) >= 0.7 * len(pairs)


@dataclass
class TableReading:
    """A table as read: its grid, whether it is a table of contents, and its confidence with the reasons."""

    grid: Grid
    header_rows: int
    table_of_contents: bool
    confidence: str | None
    reasons: list[str] = field(default_factory=list)
    merged: list[Merge] = field(default_factory=list)  # MYK-S6-22


def read_table(
    model: TableStructureModel, table: UprightTable, scale: float, page_count: int, from_ocr: bool
) -> TableReading:
    """Read an upright table: from its ruling lines when they give a whole table (MYK-S6-22), else structure from the
    model, refill from the words, header check, row labels; then its confidence."""
    lattice = read_lattice(table.box, table.rulings or [], table.words)
    if lattice is not None:
        rows = _header_rows_of(lattice.grid)
        if is_table_of_contents(lattice.grid, page_count):
            return TableReading(lattice.grid, rows, True, None, merged=lattice.merged)
        level, reasons = _lattice_confidence(lattice.grid, from_ocr)
        reasons += _damage(lattice.grid, lattice.merged)
        return TableReading(lattice.grid, rows, False, level, reasons, lattice.merged)
    placement = model.structure(table, scale)
    grid = placement.grid
    tokens = line_tokens(table.words, table.box)
    verdict = check_header(grid, table.words, table.box, table.rulings or [], table.seams or []) if grid else None
    checked = verdict.grid if verdict else grid
    labelled, labels = (
        regroup_labels(checked, table.words, table.box, table.rulings or []) if checked else (checked, None)
    )
    rows = _header_rows_of(labelled)
    merged = placement.merged if labelled == grid else []  # the checks changed the grid: its spans no longer fit
    if labelled and is_table_of_contents(labelled, page_count):
        return TableReading(labelled, rows, True, None, merged=merged)
    unplaced, doubled = [w.text for w in placement.unplaced], [w.text for w in placement.doubled]
    level, reasons = _confidence(labelled, placed_share(grid, tokens), verdict, labels, from_ocr, unplaced, doubled)
    return TableReading(labelled, rows, False, level, reasons + _damage(labelled, merged), merged)


_ARABIC_LETTER = re.compile("[\u0621-\u064a\u066e-\u06d3\u06fa-\u06ff]")  # the detector reads Arabic words only


def _damage(grid: Grid, merged: list[Merge]) -> list[str]:
    """MYK-S6-22 (C1): the Arabic words of a table still damaged after the OCR re-read, each merged cell counted once.
    A reason, not a lower confidence: the cells are right, some letters are not."""
    covered = {(i, j) for m in merged for i in range(m.row, m.row + m.row_span)
               for j in range(m.col, m.col + m.col_span) if (i, j) != (m.row, m.col)}  # fmt: skip
    bad = [word for i, row in enumerate(grid) for j, cell in enumerate(row) if (i, j) not in covered
           for word in cell.split() if _ARABIC_LETTER.search(word) and is_damaged_arabic_word(word)]  # fmt: skip
    if not bad:
        return []
    listed = " ".join(bad[:12]) + (" …" if len(bad) > 12 else "")
    return [f"{len(bad)} damaged Arabic word{'s' if len(bad) != 1 else ''}: {listed}"]


def _lattice_confidence(grid: Grid, from_ocr: bool) -> tuple[str, list[str]]:
    """Return the confidence of a table read from its ruling lines: its cells are the page's own."""
    level, reasons = "high", ["cells from the page's ruling lines"]
    if from_ocr:
        level = "medium"
        reasons.append("words read by OCR")
    withheld = sum(cell.count(WITHHELD) for row in grid for cell in row)
    if withheld:
        level = "low"
        reasons.append(f"{withheld} numbers unreadable: the two OCR readers disagree")
    return level, reasons


def _header_rows_of(grid: Grid) -> int:
    """Return a grid's header rows; a grid with no value row (a form) has its first row as header."""
    rows = header_rows(grid) if grid else 0
    if grid and rows >= len(grid):
        rows = 1 if len(grid) > 1 else 0
    return rows


def _lower(level: str, cap: str) -> str:
    """Return the lower of two confidence levels."""
    return min(level, cap, key=_LEVELS.index)


def _confidence(grid: Grid, share: float | None, verdict: HeaderCheck | None, labels: LabelReport | None,
                from_ocr: bool, unplaced: Sequence[str] = (), doubled: Sequence[str] = ()) -> tuple[str, list[str]]:  # fmt: skip
    """Return a table's confidence level and its reasons, from the checks it went through."""
    if not grid:
        return "low", ["no grid"]
    level, reasons = "high", []
    for words, where in ((unplaced, "in no cell"), (doubled, "in two cells")):
        if words:
            level = "low"
            listed = " ".join(words[:12]) + (" …" if len(words) > 12 else "")
            reasons.append(f"{len(words)} word{'s' if len(words) != 1 else ''} {where}: {listed}")
    if share is None:
        reasons.append("no printed numbers to check (text table)")
    elif share < 1.0:
        level = "low" if share < 0.95 else _lower(level, "medium")
        reasons.append(f"{round(100 * share)}% of the printed numbers placed in cells")
    if verdict is not None and verdict.disagree > verdict.fixed:
        level = "low"
        reasons.append("the page contradicts the header the model built")
    elif verdict is not None and verdict.fixed:
        level = _lower(level, "medium")
        reasons.append("header corrected from the page geometry")
    if header_rows(grid) > 1:
        level = _lower(level, "medium")
        reasons.append("multi-level header not checked by a second model")
    if from_ocr:
        level = _lower(level, "medium")
        reasons.append("words read by OCR")
    withheld = sum(cell.count(WITHHELD) for row in grid for cell in row)
    if withheld:
        level = "low"
        reasons.append(f"{withheld} numbers unreadable: the two OCR readers disagree")
    if labels is not None and not labels.ok:
        failed = [name for name, passed in labels.checks.items() if not passed]
        level = "low" if failed else _lower(level, "medium")
        reasons += [f"row labels: {reason}" for reason in labels.reasons]
    elif labels is not None and labels.changed_rows:
        reasons.append(f"row labels wrapped over several lines put back on their rows ({labels.changed_rows} rows)")
    return level, reasons
