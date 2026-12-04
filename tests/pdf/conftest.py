"""Shared helpers for the PDF tests: a minimal PDF writer, and switches for the model and corpus tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from .fetch_corpus import corpus_directory

MODELS_ENV = "QFPYTOOLBOX_PDF_MODELS"


def make_pdf(pages: list[list[tuple[float, float, float, str]]], size: tuple[float, float] = (595.0, 842.0)) -> bytes:
    """Return a PDF whose pages print ``(x, y_from_top, font_size, text)`` lines in Helvetica (ASCII text only)."""
    width, height = size
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", "", "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for lines in pages:
        stream = "".join(
            f"BT /F1 {font_size} Tf {x} {height - y - font_size} Td ({_escaped(text)}) Tj ET\n"
            for x, y, font_size, text in lines
        )
        objects.append(f"<< /Length {len(stream.encode('latin-1'))} >>\nstream\n{stream}endstream")
        content = len(objects)
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content} 0 R >>"
        )
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{offset:010d} 00000 n \n" for offset in offsets).encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def _escaped(text: str) -> str:
    """Return text escaped for a PDF literal string."""
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def paragraph_page(top: float = 72.0, lines: int = 12) -> list[tuple[float, float, float, str]]:
    """Return one page of plain sentences, enough to count as a text page."""
    return [
        (72.0, top + 16 * k, 11.0, f"Line {k + 1} of a plain paragraph about quarterly figures.") for k in range(lines)
    ]


@pytest.fixture
def pdf_file(tmp_path: Path):
    """Return a function writing a generated PDF under ``tmp_path`` and returning its path."""

    def write(pages: list, name: str = "generated.pdf", size: tuple[float, float] = (595.0, 842.0)) -> str:
        path = tmp_path / name
        path.write_bytes(make_pdf(pages, size))
        return str(path)

    return write


@pytest.fixture
def corpus():
    """Return a function giving a test file's path, skipping the test when the file is absent.

    Files are read from ``$QFPYTOOLBOX_PDF_CORPUS``, else from the local backup folder
    (``~/.local/share/qfpytoolbox/pdf-test-corpus``) that ``python tests/pdf/fetch_corpus.py`` fills from the
    publishers. See ``tests/pdf/CORPUS.md``.
    """
    folder = corpus_directory()

    def path_of(name: str) -> str:
        path = folder / name
        if not path.is_file():
            pytest.skip(f"{name} not in {folder}: run python tests/pdf/fetch_corpus.py")
        return str(path)

    return path_of


@pytest.fixture(scope="session")
def extractor():
    """Return one CPU extractor for every model test, skipping when the models are not enabled."""
    if os.environ.get(MODELS_ENV) != "1":
        pytest.skip(f"set {MODELS_ENV}=1 to run the tests that load the PDF models")
    pytest.importorskip("torch")
    from qfpytoolbox.pdf import PdfExtractionParameters, PdfExtractor

    return PdfExtractor(PdfExtractionParameters(device="cpu", max_file_bytes=20 * 1024 * 1024))
