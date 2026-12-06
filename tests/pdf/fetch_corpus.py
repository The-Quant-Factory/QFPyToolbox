"""Download the PDF test files from their publishers, checked against pinned SHA-256 checksums.

The files are third-party documents, so they are never stored in this repository: each one is fetched from its
original publisher (GitHub links are pinned to a commit) and kept only if its checksum matches. A file that cannot
be downloaded, or whose content changed, is reported and left out; the tests that need it are then skipped.

Local backup: a verified copy of every file is kept in ``DEFAULT_DIRECTORY``
(``~/.local/share/qfpytoolbox/pdf-test-corpus``). The tests read that folder when ``QFPYTOOLBOX_PDF_CORPUS`` is not
set, and this script reuses any file already there whose checksum matches, so a publisher link that breaks later
does not lose the file. To restore a broken link, copy the backed-up file to CI's corpus folder, or host it
elsewhere and update its ``url`` below (the checksum stays the same).

Usage::

    python tests/pdf/fetch_corpus.py              # into the backup folder (or $QFPYTOOLBOX_PDF_CORPUS)
    python tests/pdf/fetch_corpus.py FOLDER       # into FOLDER, copying from the backup when it has the file
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

__all__ = ["CORPUS", "DEFAULT_DIRECTORY", "TestFile", "corpus_directory", "fetch_corpus"]

DEFAULT_DIRECTORY = Path.home() / ".local" / "share" / "qfpytoolbox" / "pdf-test-corpus"
CORPUS_ENV = "QFPYTOOLBOX_PDF_CORPUS"
_USER_AGENT = "Mozilla/5.0 (X11; Linux) qfpytoolbox-pdf-tests"  # the World Bank refuses clients without one
_WORLD_BANK = "https://openknowledge.worldbank.org/server/api/core/bitstreams"


@dataclass(frozen=True)
class TestFile:
    """A test file: its local name, where it is downloaded from, its checksum, and its licence."""

    __test__ = False  # not a pytest test class

    name: str
    url: str
    sha256: str
    licence: str


CORPUS = [
    TestFile(
        "docling__2206.01062_pg3.pdf",
        "https://raw.githubusercontent.com/docling-project/docling/011469074fe53bdde54315ee1120c40710c3c00a"
        "/tests/data/pdf_password/sources/2206.01062_pg3.pdf",
        "2bec8dacdd842a2e6f62fd9bf555e5b278cf9237fb1de2593bd515046bb71279",
        "docling test data, MIT",
    ),
    TestFile(
        "pypdf__libreoffice-writer-password.pdf",
        "https://raw.githubusercontent.com/py-pdf/sample-files/faa0584433d12ec7be93ea0069009eb8ab0f37fa"
        "/005-libreoffice-writer-password/libreoffice-writer-password.pdf",
        "3e333bff0196d0c5320f40cdd1b7a3abd21b316de79de3c0f9083accdaef9358",
        "py-pdf sample files, CC BY-SA 4.0",
    ),
    TestFile(
        "worldbank__arabic_teaching_AR.pdf",
        f"{_WORLD_BANK}/ed124f5f-5e6f-5a95-aea0-1990405915b3/content",
        "45bbdf425d6dd705c4ecc19803a90cdc2063bcdfb16ba0e7353a6c954f7676ca",
        "World Bank, CC BY 3.0 IGO",
    ),
    TestFile(
        "insee__IR34_chomage_4T2024.pdf",
        "https://www.insee.fr/fr/statistiques/fichier/version-html/8351234/IR34_Chomage_4T2024.pdf",
        "9ec6f7030deaebe64bafb571f83c9cfa707e75a26bdddc6b971318124f6810ac",
        "INSEE, Licence Ouverte 2.0",
    ),
    TestFile(
        "worldbank__mena_spring2024_AR.pdf",
        f"{_WORLD_BANK}/5e52695c-0670-41c0-936d-b16078534b65/content",
        "335c6f475862f32deb3d453d1a1128cb40437cbb7f59a6eccf64f2b475d796cf",
        "World Bank, CC BY 3.0 IGO",
    ),
    TestFile(
        "worldbank__yemen_2025_b.pdf",
        f"{_WORLD_BANK}/03674994-3588-4024-80a1-77ee566684af/content",
        "5cb304d8cd61506f4cfff2d2a68ed21249f4aeca8a6818b69ccc0f8ba6b6c685",
        "World Bank, CC BY 3.0 IGO",
    ),
    TestFile(
        "hcp__questions_recensement_2024_AR.pdf",
        "https://www.hcp.ma/file/241672/",
        "39c0547dea0bbc9628618a355f7ab61945d760038ccc4e32ea085744e751e983",
        "Haut-Commissariat au Plan (Morocco), conditions of use of hcp.ma",
    ),
    TestFile(
        "hcp__resultats_rgph2024_AR.pdf",
        "https://www.hcp.ma/file/242676/",
        "5264b15ea40d661921092a758d67f01e77cc0a15c6cc958327d470d75dd33626",
        "Haut-Commissariat au Plan (Morocco), conditions of use of hcp.ma",
    ),
]


def corpus_directory() -> Path:
    """Return the folder the tests read: ``$QFPYTOOLBOX_PDF_CORPUS``, else the local backup folder."""
    return Path(os.environ.get(CORPUS_ENV) or DEFAULT_DIRECTORY)


def _sha256(path: Path) -> str:
    """Return a file's SHA-256 in hex."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _verified(path: Path, sha256: str) -> bool:
    """Return True when ``path`` exists and has the expected checksum."""
    return path.is_file() and _sha256(path) == sha256


def _download(test_file: TestFile, target: Path) -> str | None:
    """Download a test file to ``target`` when its checksum matches; return the problem otherwise, None on success."""
    request = urllib.request.Request(test_file.url, headers={"User-Agent": _USER_AGENT})
    handle, temporary = tempfile.mkstemp(dir=target.parent, suffix=".part")
    try:
        with os.fdopen(handle, "wb") as out, urllib.request.urlopen(request, timeout=120) as response:
            shutil.copyfileobj(response, out)
        if _sha256(Path(temporary)) != test_file.sha256:
            return "content changed at the source (checksum mismatch)"
        os.replace(temporary, target)
        return None
    except OSError as error:  # URLError and HTTPError are OSErrors
        return f"download failed: {error}"
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _fetch_one(test_file: TestFile, folder: Path, backup: Path) -> str | None:
    """Put one verified file in ``folder``: already there, copied from the backup, or downloaded."""
    target = folder / test_file.name
    if _verified(target, test_file.sha256):
        return None
    copy = backup / test_file.name
    if copy != target and _verified(copy, test_file.sha256):
        shutil.copyfile(copy, target)
        return None
    return _download(test_file, target)


def fetch_corpus(folder: Path, backup: Path = DEFAULT_DIRECTORY) -> dict[str, str]:
    """Fill ``folder`` with the verified test files and keep ``backup`` up to date; return ``{name: problem}``.

    The backup is refreshed with every file verified in ``folder``, so it always holds the last good copy.
    """
    folder.mkdir(parents=True, exist_ok=True)
    problems = {}
    for test_file in CORPUS:
        problem = _fetch_one(test_file, folder, backup)
        if problem:
            problems[test_file.name] = problem
            continue
        if backup != folder:
            backup.mkdir(parents=True, exist_ok=True)
            if not _verified(backup / test_file.name, test_file.sha256):
                shutil.copyfile(folder / test_file.name, backup / test_file.name)
    sums = "".join(f"{t.sha256}  {t.name}\n" for t in CORPUS if t.name not in problems)
    (folder / "SHA256SUMS").write_text(sums, encoding="ascii")
    return problems


def main(arguments: list[str]) -> int:
    """Fetch the test files into the folder given (else the default one) and report what is missing."""
    folder = Path(arguments[0]) if arguments else corpus_directory()
    problems = fetch_corpus(folder)
    print(f"{len(CORPUS) - len(problems)} of {len(CORPUS)} test files in {folder} (backup: {DEFAULT_DIRECTORY})")
    for name, problem in problems.items():
        print(f"  missing {name}: {problem}")
    return 0  # missing files only skip their tests


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
