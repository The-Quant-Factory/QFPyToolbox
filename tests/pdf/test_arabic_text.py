"""MYK-S6-22 (A1-A9, V1): Arabic text read as printed, in tables and text blocks alike.

Every case comes from the questionnaire of HCP's 2024 census (``hcp__questions_recensement_2024_AR.pdf``): the word
boxes below are the ones QFPyToolbox 24d1d21 read there (text layer, or OCR on its damaged pages), so each test pins
the step that went wrong, with no model.
"""

from __future__ import annotations

from qfpytoolbox.pdf.arabic_damage import merge_reread
from qfpytoolbox.pdf.geometry import join_words
from qfpytoolbox.pdf.layout import Region
from qfpytoolbox.pdf.pages import _text_elements
from qfpytoolbox.pdf.text_cleanup import clean_page_words
from qfpytoolbox.pdf.words import Word


def line(*words: tuple[str, float, float], top: float = 319.3, bottom: float = 331.3) -> list[Word]:
    """Return the words of one printed line from ``(text, x0, x1)``."""
    return [Word(text, x0, top, x1, bottom) for text, x0, x1 in words]


def test_a1_a_word_the_text_layer_split_at_its_tatweel_is_one_word() -> None:
    """Page 1, "الرمز" printed stretched (الرمــــــز): the text layer gives two pieces that overlap."""
    pieces = [Word("الر", 377.5, 245.5, 388.4, 257.5), Word("مز", 364.7, 245.5, 378.9, 257.5, raw="مــــــز")]
    assert [w.text for w in clean_page_words(pieces)] == ["الرمز"]


def test_a1_ocr_never_splits_a_stretched_word_in_two() -> None:
    """Page 1, "الجغـــرافي": OCR reads the stretch as a gap (الجغ رفي) and loses a letter; the text layer's word
    stays (its own final yeh is lost in the PDF itself, which no rule can see)."""
    layer = [Word("الجغراف", 313.7, 245.5, 362.8, 257.5, raw="الجـــــــــغـــــــــــــــــراف")]
    ocr = [Word("الجغ", 338.0, 242.3, 364.0, 260.3), Word("رفي", 312.1, 243.0, 326.2, 260.3)]
    assert [w.text for w in merge_reread(layer, ocr)] == ["الجغراف"]


def test_a2_ocr_never_glues_two_words_the_text_layer_separates() -> None:
    """Page 3, "خلال السنة": two words in the text layer, one OCR word "خلالالسنة" with the same letters."""
    layer = [Word("خلال", 479.1, 492.9, 500.3, 504.9), Word("السنة", 454.7, 492.9, 476.4, 504.9)]
    ocr = [Word("خلالالسنة", 454.0, 491.8, 499.0, 504.4)]
    merged = merge_reread(layer, ocr)
    assert sorted(w.text for w in merged) == ["السنة", "خلال"]
    assert all(w.reread == "ocr" for w in merged), "the letters were checked by OCR"


def test_a2_ocr_joins_the_pieces_of_one_word_the_text_layer_split() -> None:
    """Page 2, "أفراد": the text layer splits it after a letter that does not join, into pieces that overlap
    ("أفر" 346.5-358.8, "اد" 340.7-348.2); OCR's one word is taken (24d1d21 had it whole; found in step 3)."""
    layer = [Word("أفر", 346.5, 83.6, 358.8, 95.6), Word("اد", 340.7, 83.6, 348.2, 95.6)]
    ocr = [Word("أفراد", 340.0, 83.0, 359.0, 96.0)]
    assert [w.text for w in merge_reread(layer, ocr)] == ["أفراد"]


def test_a5_an_ocr_word_keeps_the_brackets_of_the_word_it_replaces() -> None:
    """Page 5, "(مشيا)": OCR reads the letters, not the brackets."""
    layer = [Word("(مشيا)", 309.7, 314.5, 335.9, 326.5)]
    ocr = [Word("مشيا", 311.8, 312.8, 330.5, 327.6)]
    assert [w.text for w in merge_reread(layer, ocr)] == ["(مشيا)"]


def test_a6_a_bracket_read_in_visual_order_is_put_back_in_reading_order() -> None:
    """Page 4, "(ما بين 1 شتنبر 2019 و31 غشت 2024)": the text layer gives ")2024", the bracket where it is drawn."""
    words = line(("(ما", 422.1, 433.7), ("بين", 406.7, 419.7), ("1", 398.1, 404.2), ("شتنبر", 371.9, 395.4),
                 ("2019", 345.9, 370.0), ("و", 337.7, 343.1), ("31", 325.7, 337.8), ("غشت", 297.7, 322.8),
                 (")2024", 267.1, 295.0))  # fmt: skip
    assert join_words(words) == "(ما بين 1 شتنبر 2019 و 31 غشت 2024)"


def test_a7_numbers_inside_an_arabic_line_follow_its_direction() -> None:
    """Page 3, "الدراسة خلال السنة 2023 - 2024": three of five words have no letter, and the line was read left to
    right ("2024 - 2023 خلالالسنة الدراسة"). Only words with letters say a line's direction."""
    words = [Word("الدراسة", 502.9, 491.8, 533.5, 504.4), Word("خلالالسنة", 454.0, 491.8, 499.0, 504.4),
             Word("2023", 427.9, 492.9, 452.0, 504.9), Word("-", 424.1, 492.9, 427.8, 504.9),
             Word("2024", 399.7, 492.9, 424.0, 504.9)]  # fmt: skip
    assert join_words(words) == "الدراسة خلالالسنة 2023 - 2024"


def test_a8_a_taller_word_touching_a_line_starts_the_next_line() -> None:
    """Page 5, "كيفية استعمال تجهيزات / المسكن": OCR's box for "المسكن" is taller and touches the first line by
    1.8 points, and it was taken for a raised mark of that line ("كيفية المسكن استعمال تجهيزات")."""
    words = [Word("كيفية", 519.5, 223.6, 541.1, 238.3), Word("استعمال", 483.5, 223.9, 517.0, 238.7),
             Word("تجهيزات", 447.1, 224.3, 478.1, 239.0), Word("المسكن", 510.8, 237.2, 542.9, 255.6)]  # fmt: skip
    assert join_words(words) == "كيفية استعمال تجهيزات المسكن"


def test_a10_a_smaller_line_just_under_a_line_is_the_next_line() -> None:
    """Census p. 12, "عدد الجماعات / Number of communes": the English line is smaller and touches the Arabic line by
    1 point; its words were taken for raised marks ("Number الجماعات of communes عدد"). A raised mark's centre lies
    inside the line it marks."""
    words = [Word("الجماعات", 186.0, 84.4, 216.0, 94.9), Word("عدد", 218.0, 84.4, 230.0, 94.9),
             Word("Number", 176.0, 93.85, 201.0, 101.17), Word("of", 203.0, 93.85, 210.0, 101.17),
             Word("communes", 212.0, 93.85, 247.0, 101.17)]  # fmt: skip
    assert join_words(words) == "عدد الجماعات Number of communes"


def test_a9_correct_lines_are_unchanged() -> None:
    assert join_words([Word("2023", 100, 100, 130, 110), Word("*", 130.5, 98, 134, 104)]) == "2023 *"
    assert join_words(line(("Taux", 100, 130), ("de", 132, 145), ("chômage", 147, 190))) == "Taux de chômage"
    assert join_words(line(("المندوبية", 300, 360), ("السامية", 240, 295), ("للتخطيط", 180, 235))) == (
        "المندوبية السامية للتخطيط")  # fmt: skip
    layer = [Word("نوع", 500, 100, 520, 112), Word("2,5-", 460, 100, 480, 112)]
    ocr = [Word("نوع", 499, 99, 521, 113)]
    assert sorted(w.text for w in merge_reread(layer, ocr)) == sorted(["نوع", "2,5-"])


def test_v1_a_text_block_put_in_review_says_why() -> None:
    """Page 1's title: re-read by OCR on a damaged page, put in review with no reason."""
    words = [Word("المندوبية", 300, 80, 360, 95, reread="ocr"), Word("السامية", 240, 80, 295, 95, reread="ocr")]
    elements = _text_elements(1, [Region("title", (150, 70, 450, 100), 0.9)], words, set(), False, True)
    assert len(elements) == 1
    assert elements[0].in_review
    assert elements[0].reasons == ["Arabic re-read by OCR on a page whose text layer is damaged"]


def test_a11_ocr_losing_letters_of_a_sound_word_keeps_the_text_layer() -> None:
    """Repères p. 2: the page is re-read for its damaged words, and OCR read the sound "(بمليون" as "(مليون" and
    "الرصيد" as "د" (75 such words on the page, none mended). One OCR word over one sound text-layer word, reading a
    strict part of its letters, lost them: the text layer's word stays."""
    layer = [Word("(بمليون", 500.8, 300.6, 513.0, 315.0), Word("الرصيد", 400.0, 300.6, 430.0, 315.0)]
    ocr = [Word("(مليون", 500.5, 300.0, 513.2, 315.2), Word("د", 400.2, 300.0, 430.1, 315.2)]
    assert sorted((w.text, w.reread) for w in merge_reread(layer, ocr)) == [("(بمليون", ""), ("الرصيد", "")]


def test_a11_ocr_still_mends_damaged_words_and_splits_glued_ones() -> None:
    """Résultats: "الأهداؾ" holds a letter outside the alphabet; the questionnaire's "جهازكمبيوتر" is two words the
    text layer glued, read back as two; "المإسسات" is a whole word with a wrong letter, not a lost one."""
    layer = [Word("الأهداؾ", 300, 100, 340, 112), Word("جهازكمبيوتر", 200, 100, 260, 112),
             Word("المإسسات", 100, 100, 150, 112)]  # fmt: skip
    ocr = [Word("الأهداف", 300, 100, 340, 112), Word("كمبيوتر", 200, 100, 232, 112), Word("جهاز", 234, 100, 260, 112),
           Word("المؤسسات", 100, 100, 150, 112)]  # fmt: skip
    assert sorted(w.text for w in merge_reread(layer, ocr)) == sorted(["الأهداف", "كمبيوتر", "جهاز", "المؤسسات"])


def test_a12_ocr_gluing_two_sound_words_keeps_them_and_their_widthless_letter() -> None:
    """Questionnaire p. 5: the text layer has "(لا" and "ينتم" a space apart, and the final "ي" of "ينتمي" drawn with
    no width inside "ينتم". OCR read one word, "(الاينتمي". A glyph with no width inside one word is part of that word
    (at its end when nearer the word's left edge); one OCR word over two whole sound words glued them: the text
    layer's words stay, letters differing or not."""
    layer = [Word("(لا", 464.3, 695.4, 474.6, 707.4), Word("ينتم", 441.0, 695.4, 462.0, 707.4),
             Word("ي", 445.0, 695.4, 445.0, 707.4)]  # fmt: skip
    ocr = [Word("(الاينتمي", 440.5, 695.0, 475.0, 707.8)]
    merged = merge_reread(layer, ocr)
    assert sorted(w.text for w in merged) == sorted(["(لا", "ينتمي"])
    assert all(w.reread == "ocr" for w in merged)


def test_a12_a_widthless_letter_is_joined_only_when_ocr_reads_the_joined_word() -> None:
    """Questionnaire p. 4: "الحالى" and a "ي" with no width at its end; OCR read "الحالي". Joined, "الحالىي" is no
    word OCR read: nothing is joined, OCR's word is taken as before. Same for "لتلقي" and a widthless "ر"."""
    layer = [Word("الحالى", 300.0, 100.0, 330.0, 112.0), Word("ي", 301.0, 100.0, 301.0, 112.0)]
    assert [w.text for w in merge_reread(layer, [Word("الحالي", 299.5, 99.5, 330.5, 112.5)])] == ["الحالي"]
    layer = [Word("لتلقي", 300.0, 100.0, 330.0, 112.0), Word("ر", 314.0, 100.0, 314.0, 112.0)]
    assert [w.text for w in merge_reread(layer, [Word("لتلقي", 299.5, 99.5, 330.5, 112.5)])] == ["لتلقي"]


def test_a12_a_widthless_letter_nearer_the_right_edge_starts_the_word() -> None:
    layer = [Word("نتمي", 441.0, 695.4, 462.0, 707.4), Word("ي", 460.0, 695.4, 460.0, 707.4)]
    assert [w.text for w in merge_reread(layer, [Word("ينتمي", 440.0, 695.0, 463.0, 707.8)])] == ["ينتمي"]


def test_a12_with_no_ocr_word_over_it_a_widthless_letter_stays_apart() -> None:
    layer = [Word("نتمي", 441.0, 695.4, 462.0, 707.4), Word("ي", 460.0, 695.4, 460.0, 707.4)]
    assert sorted(w.text for w in merge_reread(layer, [])) == ["نتمي", "ي"]
