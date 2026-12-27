"""MYK-S6-22 (P1, P2, A4, V2): the questionnaire of HCP's 2024 census read as printed, with the models.

Every table of this document is fully ruled. Before MYK-S6-22 (24d1d21) all five were rated medium, none in review,
and page 5's table lost two rows, wrote one twice and mixed a merged label with three items (bank question N38).
Expected values are read off the printed pages.
"""

from __future__ import annotations

import re

import pytest

from qfpytoolbox.pdf.document import filled_grid

from .fetch_corpus import corpus_directory

QUESTIONNAIRE = "hcp__questions_recensement_2024_AR.pdf"


@pytest.fixture(scope="module")
def questionnaire(extractor):
    """The whole questionnaire, extracted once."""
    path = corpus_directory() / QUESTIONNAIRE
    if not path.is_file():
        pytest.skip(f"{QUESTIONNAIRE} not in {path.parent}: run python tests/pdf/fetch_corpus.py")
    extractor.parameters.pages = None
    return extractor.extract(str(path))


def tables(document) -> list:
    """Return the document's table elements."""
    return list(document.elements[document.elements["element_type"] == "table"].itertuples(index=False))


def rows_holding(grid: list[list[str]], text: str) -> list[int]:
    """Return the rows with a cell holding ``text``."""
    return [i for i, row in enumerate(grid) if any(text in cell for cell in row)]


@pytest.mark.pdf_corpus
def test_p1_page_5_table_as_printed(questionnaire) -> None:
    table = next(t for t in tables(questionnaire) if t.page == 5)
    assert table.confidence == "high"
    assert "cells from the page's ruling lines" in table.confidence_reasons
    assert not table.in_review
    cells = questionnaire.table_cells[questionnaire.table_cells["element_id"] == table.element_id]
    grid = filled_grid(questionnaire, table.element_id)
    label = cells[cells["text"].str.contains("المسافة") & (cells["row_span"] == 6)]
    assert len(label) == 1, "the facilities label: written once, over its 6 rows"
    assert (cells["text"].str.contains("المسافة بالكيلومتر")).sum() == 1  # row 17's water-point distance is its own
    block = range(int(label.iloc[0]["row"]), int(label.iloc[0]["row"]) + 6)
    assert all(grid[i][0] == "X" and grid[i][1] == "X" for i in block)
    for item in ("معبدة", "سالك", "ابتدائية", "إعدادية", "تأهيلية", "صحي"):
        assert len([i for i in rows_holding(grid, item) if i in block]) == 1, item
    assert len(rows_holding(grid, "للطبخ")) == 1, "cooking fuel: once"
    assert len(rows_holding(grid, "المتجددة")) == 1, "renewable energy: present"
    assert rows_holding(grid, "تصريف"), "waste water disposal: present"
    words = [cell for row in grid for cell in row[2:]]
    assert not any(re.search(r"(^|\s)X(\s|$)", cell) for cell in words if re.search(r"[\u0620-\u064A]", cell))


@pytest.mark.pdf_corpus
def test_p2_every_table_of_the_questionnaire_from_its_lines(questionnaire) -> None:
    found = tables(questionnaire)
    assert len(found) == 5
    for table in found:
        assert table.confidence == "high", (table.element_id, table.confidence_reasons)
        assert "words in no cell" not in table.confidence_reasons
        assert "words in two cells" not in table.confidence_reasons
    grids = {t.page: filled_grid(questionnaire, t.element_id) for t in found}
    assert rows_holding(grids[3], "نوع التعليم"), "page 3: the type of education row"
    assert any("المطولة" in row and "القصيرة" in row for row in grids[4]), "page 4: the sub-header row"
    cells = questionnaire.table_cells
    summary = cells[cells["text"].str.contains("خلاصة البحث")]
    assert len(summary) == 1 and bool(summary.iloc[0]["is_header"]), "page 5: a section header inside the table"
    assert int(summary.iloc[0]["row_span"]) == 2


@pytest.mark.pdf_corpus
def test_a4_damaged_arabic_is_read_again_or_flagged(questionnaire) -> None:
    """Page 2, "حدة الصعوبات التي يمكن أن يواجهها الشخص عند أدائه لأنشطة معينة": after 24d1d21's re-read it was
    "التىيكن أن يواجها الشخص عن أائه لأنشطة م ّ عین ة"."""
    table = next(t for t in tables(questionnaire) if t.page == 2)
    text = " ".join(questionnaire.table_cells.loc[questionnaire.table_cells["element_id"] == table.element_id, "text"])
    read = {"يمكن", "أدائه"} <= set(re.sub(r"[^\w\s]", " ", text).split())
    assert read or "damaged Arabic words" in table.confidence_reasons
    assert "ی" not in text or "damaged Arabic words" in table.confidence_reasons


@pytest.mark.pdf_corpus
def test_v2_the_logo_text_is_read(questionnaire) -> None:
    page_1 = questionnaire.elements[questionnaire.elements["page"] == 1]
    logos = page_1[page_1["label"] == "logo"]
    assert logos["text"].str.contains("المملكة المغربية").any()
    reviewed = page_1[page_1["in_review"].astype(bool)]
    assert (reviewed["confidence_reasons"].fillna("").str.len() > 0).all(), "every review says why"
