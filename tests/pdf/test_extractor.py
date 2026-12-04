"""Inputs, limits, parameters and the output dataset. Text-layer tests need the [pdf] extra; none loads a model."""

from __future__ import annotations

import pytest

from qfpytoolbox.dataset import read_dataset, write_dataset
from qfpytoolbox.io import FileSystemMedia
from qfpytoolbox.parameters import read_parameters, write_parameters
from qfpytoolbox.pdf import (
    DEFAULT_MAX_FILE_BYTES,
    ExtractedDocument,
    PdfExtractionParameters,
    PdfExtractor,
    PdfRejected,
)
from qfpytoolbox.pdf.assembly import Element
from qfpytoolbox.pdf.document import build_document, table_frame, to_markdown
from qfpytoolbox.pdf.pages import PageResult, render_scale

from .conftest import make_pdf, paragraph_page


def test_default_parameters() -> None:
    parameters = PdfExtractionParameters()
    assert parameters.max_file_bytes == DEFAULT_MAX_FILE_BYTES == 5 * 1024 * 1024
    assert parameters.device == "auto"


def test_parameters_are_validated() -> None:
    with pytest.raises(ValueError):
        PdfExtractionParameters(device="tpu")
    with pytest.raises(ValueError):
        PdfExtractionParameters(pages=[0])
    with pytest.raises(ValueError):
        PdfExtractionParameters(max_page_pixels=0)


def test_parameters_round_trip(tmp_path) -> None:
    write_parameters(str(tmp_path / "pdf.json"), PdfExtractionParameters(device="cpu", pages=[1, 3]))
    loaded = read_parameters(PdfExtractionParameters, FileSystemMedia(str(tmp_path)), "pdf.json")
    assert loaded.device == "cpu" and loaded.pages == [1, 3]


def test_oversize_bytes_are_refused_before_reading() -> None:
    extractor = PdfExtractor(PdfExtractionParameters(max_file_bytes=100))
    with pytest.raises(PdfRejected, match="limit"):
        extractor.extract(b"%PDF-1.4" + b"0" * 200)


def test_oversize_file_is_refused(tmp_path) -> None:
    path = tmp_path / "big.pdf"
    path.write_bytes(b"0" * 2000)
    with pytest.raises(PdfRejected):
        PdfExtractor(PdfExtractionParameters(max_file_bytes=1000)).extract(str(path))


def test_render_scale_respects_the_pixel_cap() -> None:
    assert render_scale(595, 842, 2.0, 40_000_000) == 2.0
    huge = render_scale(8000, 8000, 2.0, 40_000_000)
    assert (8000 * huge) ** 2 <= 40_000_000 * 1.0001


def test_corrupt_file_is_refused(tmp_path) -> None:
    pytest.importorskip("pypdfium2")
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4\nthis is not a pdf")
    with pytest.raises(PdfRejected, match="not a readable PDF"):
        PdfExtractor().quick_text(str(path))


def test_too_many_pages_are_refused(pdf_file) -> None:
    pytest.importorskip("pypdfium2")
    path = pdf_file([paragraph_page()] * 3)
    with pytest.raises(PdfRejected, match="page limit"):
        PdfExtractor(PdfExtractionParameters(max_pages=2)).quick_text(path)


def test_quick_text_reads_the_text_layer(pdf_file) -> None:
    pytest.importorskip("pypdfium2")
    pytest.importorskip("docling_parse")
    path = pdf_file([paragraph_page(), [(72, 72, 11, "Short")]])
    frame = PdfExtractor().quick_text(path)
    assert frame["kind"].tolist() == ["text", "short"]
    assert "quarterly figures" in frame.loc[0, "text"]


def test_bytes_source_is_read(tmp_path) -> None:
    pytest.importorskip("pypdfium2")
    pytest.importorskip("docling_parse")
    frame = PdfExtractor().quick_text(make_pdf([paragraph_page()]))
    assert len(frame) == 1


def test_document_dataset_round_trip(tmp_path) -> None:
    table = Element("table", "table", 1, (50, 100, 500, 300), text="Item | 2024\nExports | 12.5",
                    grid=[["Item", "2024"], ["Exports", "12.5"]], header_rows=1, confidence="high",
                    element_id="p1-t1", last_page=1)  # fmt: skip
    text = Element("text", "title", 1, (50, 40, 500, 60), text="Quarterly report", element_id="p1-x1", last_page=1)
    page = PageResult(1, "text", 595.0, 842.0)
    document = build_document("report.pdf", "abc", "latin", {"device": "cpu"}, [page], [text, table], 1)
    write_dataset(str(tmp_path / "doc"), document)
    loaded = read_dataset(ExtractedDocument, str(tmp_path / "doc"))
    assert loaded.file_name == "report.pdf"
    assert loaded.elements["element_id"].tolist() == ["p1-x1", "p1-t1"]
    assert table_frame(loaded, "p1-t1").to_dict("records") == [{"Item": "Exports", "2024": "12.5"}]
    assert "| Exports | 12.5 |" in to_markdown(loaded)
