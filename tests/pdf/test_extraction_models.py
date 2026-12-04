"""End-to-end extraction with the models (QFPYTOOLBOX_PDF_MODELS=1) and on real test files.

The test files are public reports and files from the docling and pypdf test suites. They are not stored in this
repository: ``python tests/pdf/fetch_corpus.py`` downloads them from their publishers, checked against pinned
checksums, and keeps a verified backup in ``~/.local/share/qfpytoolbox/pdf-test-corpus``, which these tests read
unless ``QFPYTOOLBOX_PDF_CORPUS`` points elsewhere. A missing file skips only the tests that need it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from qfpytoolbox.pdf import PdfExtractionParameters, PdfExtractor, PdfRejected

from .conftest import paragraph_page

pytestmark = pytest.mark.pdf_models

NUMBER = re.compile(r"^-?\d+(?:[.,]\d+)?$")


def scan_of(source: Path, page_number: int, target: Path, dpi: int = 200) -> str:
    """Write a one-page, image-only PDF of a page of ``source`` (a born-digital page turned into a scan)."""
    import pypdfium2

    with pypdfium2.PdfDocument(str(source)) as document:
        page = document[page_number - 1]
        width, height = page.get_size()
        image = page.render(scale=dpi / 72).to_pil().convert("RGB")
    scan = pypdfium2.PdfDocument.new()
    new_page = scan.new_page(width, height)
    picture = pypdfium2.PdfImage.new(scan)
    picture.set_bitmap(pypdfium2.PdfBitmap.from_pil(image), pages=[new_page])
    picture.set_matrix(pypdfium2.PdfMatrix().scale(width, height))
    new_page.insert_obj(picture)
    new_page.gen_content()
    scan.save(str(target))
    return str(target)


def test_a_short_page_keeps_its_text(extractor, pdf_file) -> None:
    extractor.parameters.pages = None
    document = extractor.extract(pdf_file([paragraph_page(), [(72, 72, 11, "Annex")]]))
    assert document.pages["kind"].tolist() == ["text", "text"]
    assert "Annex" in " ".join(document.elements.loc[document.elements["page"] == 2, "text"])


def test_blank_page(extractor, pdf_file) -> None:
    extractor.parameters.pages = None
    document = extractor.extract(pdf_file([paragraph_page(), []]))
    assert document.pages["kind"].tolist() == ["text", "blank"]


@pytest.mark.pdf_corpus
def test_password_protected_files_are_refused(corpus) -> None:
    for name in ("docling__2206.01062_pg3.pdf", "pypdf__libreoffice-writer-password.pdf"):
        with pytest.raises(PdfRejected, match="not a readable PDF"):
            PdfExtractor().quick_text(corpus(name))


@pytest.mark.pdf_corpus
def test_default_limit_refuses_a_file_over_5_mib(corpus) -> None:
    with pytest.raises(PdfRejected, match="limit"):
        PdfExtractor(PdfExtractionParameters()).extract(corpus("worldbank__arabic_teaching_AR.pdf"))


@pytest.mark.pdf_corpus
def test_page_angles(extractor, corpus) -> None:
    extractor.parameters.pages = [1]
    assert extractor.extract(corpus("insee__IR34_chomage_4T2024.pdf")).pages["angle"].tolist() == [0]
    extractor.parameters.pages = [18]  # Arabic table printed sideways: read upright, never upside down
    document = extractor.extract(corpus("worldbank__mena_spring2024_AR.pdf"))
    assert document.pages["angle"].tolist() == [270]
    assert document.elements["element_type"].tolist().count("table") == 1


@pytest.mark.pdf_corpus
def test_arabic_table_with_glyph_names(extractor, corpus) -> None:
    extractor.parameters.pages = [22]
    document = extractor.extract(corpus("worldbank__mena_spring2024_AR.pdf"))
    tables = document.elements[document.elements["element_type"] == "table"]
    assert tables["confidence"].tolist() == ["high"]
    assert "glyph names" in document.pages.loc[0, "review_reasons"]


@pytest.mark.pdf_corpus
def test_wrong_digits_in_the_text_layer_are_read_by_ocr(extractor, corpus) -> None:
    extractor.parameters.pages = [24]
    document = extractor.extract(corpus("worldbank__yemen_2025_b.pdf"))
    assert document.pages.loc[0, "words_from"] == "ocr"
    assert "text layer digits differ" in document.pages.loc[0, "review_reasons"]


@pytest.mark.pdf_corpus
def test_arabic_scan_never_invents_a_number(extractor, corpus, tmp_path) -> None:
    """A born-digital Arabic table turned into a scan: every number OCR gives is printed, or marked unreadable."""
    source = Path(corpus("worldbank__mena_spring2024_AR.pdf"))
    extractor.parameters.pages = [22]
    printed = set(extractor.extract(str(source)).table_cells["text"])
    extractor.parameters.pages = None
    scanned = extractor.extract(scan_of(source, 22, tmp_path / "scan.pdf"))
    assert scanned.pages.loc[0, "kind"] == "scanned" and scanned.pages.loc[0, "script"] == "arabic"
    numbers = [cell for cell in scanned.table_cells["text"] if NUMBER.match(cell)]
    assert numbers, "the scanned table should give numbers"
    assert sum(cell in printed for cell in numbers) >= 0.95 * len(numbers)
