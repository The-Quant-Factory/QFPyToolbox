"""MYK-S6-22: a ruled table's cells, merged cells included, from the lines drawn on the page. Not built yet: the
tests in ``tests/pdf/test_lattice.py`` state what it does."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from qfpytoolbox.pdf.geometry import Box
from qfpytoolbox.pdf.grid import Grid, Merge
from qfpytoolbox.pdf.words import Word

__all__ = ["Lattice", "read_lattice"]


@dataclass
class Lattice:
    """A table read from its lines: its grid (a merged cell's text in every position it covers) and merged cells."""

    grid: Grid
    merged: list[Merge] = field(default_factory=list)


def read_lattice(box: Box, rulings: Sequence[Box], words: list[Word]) -> Lattice | None:
    """Return the table inside ``box`` read from its ruling lines, None when the lines do not give a whole table."""
    raise NotImplementedError("MYK-S6-22: tests first")
