"""A page docling-parse is slow on gets a second try before pdfium reads it. The parser is a stand-in: what matters is
which pages are asked, how many times and with how much time."""

from __future__ import annotations

import pytest

from qfpytoolbox.pdf import text_layer

from .conftest import paragraph_page

pytest.importorskip("pypdfium2")

WORDS = [["parsed", 72.0, 72.0, 110.0, 84.0]]


class Parser:
    """Stands for the docling-parse child: ``slow[page]`` is how many times a page is not read in time."""

    def __init__(self, slow: dict[int, int]) -> None:
        self.slow, self.asked = dict(slow), []

    def __call__(self, path):
        return self

    def page(self, page_number, seconds):
        """Return the page's words, or None while it is slow."""
        self.asked.append((page_number, seconds))
        if self.slow.get(page_number, 0) > 0:
            self.slow[page_number] -= 1
            return None
        return WORDS

    def close(self) -> None:
        """Nothing to stop."""


def read(monkeypatch, pdf_file, slow, pages=3):
    """Read a PDF's text layer with the stand-in; the layer and what was asked."""
    parser = Parser(slow)
    monkeypatch.setattr(text_layer, "_DoclingProcess", parser)
    source = pdf_file([paragraph_page()] * pages)
    return text_layer.read_text_layer(source, list(range(1, pages + 1)), 30.0), parser.asked


def test_a_page_slow_once_is_read_at_the_second_try_with_more_time(monkeypatch, pdf_file) -> None:
    layer, asked = read(monkeypatch, pdf_file, {2: 1})
    assert [page for page, _ in asked] == [1, 2, 3, 2] and asked[-1][1] == 90.0
    assert layer.fallback_pages == [] and [word.text for word in layer.words[2]] == ["parsed"]
    assert any("second try: [2]" in note for note in layer.notes)


def test_a_page_that_always_hangs_is_read_with_pdfium_after_two_tries(monkeypatch, pdf_file) -> None:
    layer, asked = read(monkeypatch, pdf_file, {2: 9})
    assert [page for page, _ in asked] == [1, 2, 3, 2]
    assert layer.fallback_pages == [2] and len(layer.words[2]) > 1  # pdfium's words of the page
    assert [word.text for word in layer.words[3]] == ["parsed"]


def test_second_tries_stop_when_the_file_s_time_for_them_is_spent(monkeypatch, pdf_file) -> None:
    monkeypatch.setattr(text_layer, "_RETRY_BUDGET_TIMES", 0)
    layer, asked = read(monkeypatch, pdf_file, {1: 1, 2: 1})
    assert len(asked) == 3 and layer.fallback_pages == [1, 2]


def test_a_page_read_with_pdfium_is_marked_for_review(monkeypatch, extractor, pdf_file) -> None:
    monkeypatch.setattr(text_layer, "_DoclingProcess", Parser({1: 9}))
    page = extractor.extract(pdf_file([paragraph_page()])).pages.iloc[0]
    assert page["words_from"] == "pdf_text (pdfium)" and "words may be missing" in page["review_reasons"]
