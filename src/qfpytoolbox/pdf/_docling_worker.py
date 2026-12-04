"""Child process that reads a PDF's text layer with docling-parse, one page per request.

Run as ``python -m qfpytoolbox.pdf._docling_worker <pdf path>``. It reads page numbers from stdin, one per line,
and writes one JSON line per page: ``[[text, x0, top, x1, bottom], ...]`` in PDF points, top-left origin. An empty
line on stdin ends it. The parent kills it when a page takes too long (docling-parse can hang on some PDFs).
"""

from __future__ import annotations

import json
import sys


def _page_words(document, page_number: int) -> list[list]:
    """Return the words of one page as ``[text, x0, top, x1, bottom]`` lists."""
    from docling_core.types.doc.page import TextCellUnit  # noqa: PLC0415

    page = document.get_page(page_number)
    height = page.dimension.height
    words = []
    for cell in page.iterate_cells(unit_type=TextCellUnit.WORD):
        if not cell.text.strip():
            continue
        box = cell.rect.to_bounding_box()
        left, right = min(box.l, box.r), max(box.l, box.r)
        low, high = min(box.b, box.t), max(box.b, box.t)
        words.append([cell.text, left, height - high, right, height - low])
    return words


def main() -> None:
    """Serve page requests from stdin until an empty line or end of input."""
    from docling_parse.pdf_parser import DoclingPdfParser  # noqa: PLC0415

    document = DoclingPdfParser(loglevel="fatal").load(path_or_stream=sys.argv[1], lazy=True)
    for line in sys.stdin:
        if not line.strip():
            break
        sys.stdout.write(json.dumps(_page_words(document, int(line))) + "\n")
        sys.stdout.flush()
    document.unload()


if __name__ == "__main__":
    main()
