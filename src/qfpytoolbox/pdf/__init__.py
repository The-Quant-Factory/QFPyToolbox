"""PDF extraction: text, tables, charts and pictures, element by element, with where each came from.

Needs the ``pdf`` extra (``pip install "qfpytoolbox[pdf]"``)::

    from qfpytoolbox.pdf import PdfExtractionParameters, extract_pdf, table_frame

    document = extract_pdf("report.pdf", PdfExtractionParameters(device="cpu"))
    document.elements          # one row per text block, table, chart or picture, in reading order
    table_frame(document, "p3-t1")
    write_dataset("out/report", document)   # three Arrow tables and a JSON file

Values always come from the PDF's own words (or OCR word boxes for scans and pictures); models only find where things
are. Each table carries a confidence (high, medium, low) and the reasons for it.
"""

from __future__ import annotations

from qfpytoolbox.pdf.document import ExtractedDocument, table_frame, to_markdown
from qfpytoolbox.pdf.extractor import PdfExtractor, PdfRejected, extract_pdf
from qfpytoolbox.pdf.layout import LayoutRunner
from qfpytoolbox.pdf.pages import PageResult
from qfpytoolbox.pdf.parameters import DEFAULT_MAX_FILE_BYTES, PdfExtractionParameters

__all__ = [
    "DEFAULT_MAX_FILE_BYTES",
    "ExtractedDocument",
    "LayoutRunner",
    "PageResult",
    "PdfExtractionParameters",
    "PdfExtractor",
    "PdfRejected",
    "extract_pdf",
    "table_frame",
    "to_markdown",
]
