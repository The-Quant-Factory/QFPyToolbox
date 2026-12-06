# PDF test files

The end-to-end tests in `test_extraction_models.py` read eight real documents. They are third-party files, so they
are **never stored or redistributed by this repository**: `tests/pdf/fetch_corpus.py` downloads each one from its
original publisher and keeps it only when its SHA-256 matches the checksum pinned there. GitHub links are pinned to
a commit, so they do not change.

## Local backup

A verified copy of every file is kept in **`~/.local/share/qfpytoolbox/pdf-test-corpus`**. The tests read that
folder unless `QFPYTOOLBOX_PDF_CORPUS` points elsewhere, and the fetch script reuses any copy there whose checksum
matches. If a publisher link breaks, the backup still holds the last good copy: copy it where it is needed, or host
it elsewhere and update its `url` in `fetch_corpus.py` (the checksum stays the same). CI keeps the same folder in
its cache.

## Running the tests

```bash
python tests/pdf/fetch_corpus.py                         # download into the backup folder (skips files already verified)
QFPYTOOLBOX_PDF_MODELS=1 pytest tests/pdf -v             # loads the models; a missing file skips only its tests
```

## The files

| File | What it tests | Publisher | Licence |
|---|---|---|---|
| `docling__2206.01062_pg3.pdf` | password-protected file refused | docling test data | MIT |
| `pypdf__libreoffice-writer-password.pdf` | password-protected file refused | py-pdf sample files | CC BY-SA 4.0 |
| `worldbank__arabic_teaching_AR.pdf` | default 5 MiB limit refuses a 5.08 MiB file | World Bank, *Advancing Arabic Language Teaching and Learning* (2021) | CC BY 3.0 IGO |
| `insee__IR34_chomage_4T2024.pdf` | an upright multi-column page keeps angle 0 | INSEE, Informations Rapides n° 34 (Feb. 2025) | Licence Ouverte 2.0 |
| `worldbank__mena_spring2024_AR.pdf` | Arabic table printed sideways (p. 18); glyph names and a high-confidence Arabic table (p. 22); a born-digital page turned into a scan | World Bank, MENA Economic Update, Spring 2024 (Arabic) | CC BY 3.0 IGO |
| `worldbank__yemen_2025_b.pdf` | text layer with wrong digits, read by OCR (p. 24) | World Bank, Yemen economic report 2025 (Arabic) | CC BY 3.0 IGO |
| `hcp__questions_recensement_2024_AR.pdf` | Arabic text layer with two-letter shapes split (pp. 3, 5): Arabic words read again by OCR | Haut-Commissariat au Plan (Morocco), *Les questions du Recensement de 2024* | [hcp.ma conditions of use](https://www.hcp.ma/Conditions-generales-d-utilisation-Version-1-0_a2194.html) |
| `hcp__resultats_rgph2024_AR.pdf` | Arabic text layer with a wrong character map (yeh read as a tanwin, p. 3); the text layer's numbers kept when its Arabic is read by OCR (p. 8) | Haut-Commissariat au Plan (Morocco), *Résultats du RGPH 2024* (Arabic slides) | [hcp.ma conditions of use](https://www.hcp.ma/Conditions-generales-d-utilisation-Version-1-0_a2194.html) |

The download links and checksums live in `fetch_corpus.py`, the single source of truth.
