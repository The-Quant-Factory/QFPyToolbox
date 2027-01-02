"""The entry points: :func:`extract_pdf` and :class:`PdfExtractor` (models loaded once, kept for every file).

A source is a path, the file's bytes, a :class:`~qfpytoolbox.io.media.FileSystemMedia` naming the file, or a
:class:`~qfpytoolbox.io.media.MinIOMedia` (its prefix, or ``filename``, names the object; the size is checked with a
HEAD request before anything is downloaded). Files over ``max_file_bytes`` or ``max_pages`` are refused with
:class:`PdfRejected`, as are encrypted or damaged files.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import tempfile
import time
from collections import Counter
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from qfpytoolbox.pdf.arabic_damage import ArabicDamage, arabic_damage
from qfpytoolbox.pdf.assembly import assemble
from qfpytoolbox.pdf.document import ExtractedDocument, build_document
from qfpytoolbox.pdf.layout import LayoutRunner
from qfpytoolbox.pdf.models import LAYOUT_MODELS, PdfModels, resolve_device
from qfpytoolbox.pdf.orientation import page_text_angle, scan_angle_and_script, upright_copy
from qfpytoolbox.pdf.pages import MIN_TEXT_CHARS, SCALE, PageContext, PageResult, legible_chars, read_page, render_scale
from qfpytoolbox.pdf.parameters import PdfExtractionParameters
from qfpytoolbox.pdf.text_layer import TextLayer, read_text_layer

__all__ = ["PdfExtractor", "PdfRejected", "extract_pdf"]


class PdfRejected(ValueError):
    """The file is not read: too large, too many pages, encrypted, or not a readable PDF."""


def extract_pdf(source: Any, parameters: PdfExtractionParameters | None = None, *, filename: str | None = None,
                logger: Any = None) -> ExtractedDocument:  # fmt: skip
    """Return the text, tables, charts and pictures of one PDF as an :class:`ExtractedDocument`.

    Loads the models for this call only; use :class:`PdfExtractor` to read several files.
    """
    return PdfExtractor(parameters).extract(source, filename=filename, logger=logger)


@lru_cache(maxsize=1)
def code_version() -> str:
    """Return a hash of this package's source files: any change to the pipeline makes cached results stale."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _log(logger: Any, message: str, level: str = "info") -> None:
    """Send a progress message to an AsyncLogger, when one is given."""
    if logger is not None:
        logger.log(level, message)


def _is_arabic(text: str) -> bool:
    """Return True when more than 30% of a text's letters are Arabic (presentation forms included)."""
    letters = sum(1 for ch in text if ch.isalpha())
    arabic = sum(1 for ch in text if "؀" <= ch <= "ۿ" or "ﭐ" <= ch <= "﷿" or "ﹰ" <= ch <= "﻿")
    return letters > 0 and arabic / letters > 0.3


def _file_sha256(path: str) -> str:
    """Return a file's SHA-256 in hex."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class PdfExtractor:
    """Reads PDFs with one set of models, loaded on first use and kept."""

    def __init__(self, parameters: PdfExtractionParameters | None = None, *,
                 layout_runner: LayoutRunner | None = None) -> None:  # fmt: skip
        """Keep the settings; the models load on first use. ``layout_runner`` runs the layout model elsewhere.

        A page whose runner raises is marked failed like any other: the caller checks its runner after a file.
        """
        self.layout_runner = layout_runner
        self.parameters = parameters or PdfExtractionParameters()
        self._models: PdfModels | None = None

    @property
    def models(self) -> PdfModels:
        """The models (loaded lazily, each on first use)."""
        if self._models is None:
            device = resolve_device(self.parameters.device)
            self._models = PdfModels(device, LAYOUT_MODELS[self.parameters.layout_model], self.layout_runner)
        return self._models

    # -- public ------------------------------------------------------------------------------------------------

    def extract(self, source: Any, *, filename: str | None = None, logger: Any = None) -> ExtractedDocument:
        """Return one PDF's :class:`ExtractedDocument` (from the cache when it was read with the same settings)."""
        with contextlib.ExitStack() as stack:
            path, name = self._local_file(stack, source, filename)
            sha = _file_sha256(path)
            cached = self._cache_read(sha)
            if cached is not None:
                _log(logger, f"{name}: from the cache")
                return cached
            pages: list[PageResult] = []
            context = self._prepare(stack, path, logger)
            for result in self._read_pages(context, logger, name):
                pages.append(result)
            ordered = assemble([(p.page, p.width_pt, p.elements) for p in pages])
            pipeline = {**self.models.pipeline(), "code_version": code_version()}
            document = build_document(name, sha, context.language, pipeline, pages, ordered, context.page_count)
            if all(p.kind not in ("skipped", "failed") for p in pages):
                self._cache_write(sha, document)
            return document

    def iter_pages(self, source: Any, *, filename: str | None = None, logger: Any = None) -> Iterator[PageResult]:
        """Yield each page's result as soon as it is read (tables over page breaks are not joined here)."""
        with contextlib.ExitStack() as stack:
            path, name = self._local_file(stack, source, filename)
            context = self._prepare(stack, path, logger)
            yield from self._read_pages(context, logger, name)

    def quick_text(self, source: Any, *, filename: str | None = None) -> pd.DataFrame:
        """Return each page's text layer as ``page, kind, text`` without any model (scans come back empty)."""
        with contextlib.ExitStack() as stack:
            path, _ = self._local_file(stack, source, filename)
            numbers = self._page_numbers(path)
            layer = read_text_layer(path, numbers, self.parameters.page_parse_seconds)
        rows = []
        for number in numbers:
            words = layer.words.get(number, [])
            kind = "text" if legible_chars(words) >= MIN_TEXT_CHARS else ("scanned" if not words else "short")
            rows.append({"page": number, "kind": kind, "text": " ".join(word.text for word in words)})
        return pd.DataFrame(rows, columns=["page", "kind", "text"])

    # -- the file ----------------------------------------------------------------------------------------------

    def _local_file(self, stack: contextlib.ExitStack, source: Any, filename: str | None) -> tuple[str, str]:
        """Return a local path of the source (a temporary copy for bytes and object stores) and the file's name."""
        from qfpytoolbox.io.media import FileSystemMedia, MinIOMedia  # noqa: PLC0415

        limit = self.parameters.max_file_bytes
        if isinstance(source, (bytes, bytearray)):
            self._check_size(len(source))
            return _temporary_copy(stack, bytes(source)), filename or "document.pdf"
        if isinstance(source, MinIOMedia):
            key = source._object_key(filename)
            self._check_size(int(source._client.head_object(Bucket=source.bucket, Key=key)["ContentLength"]))
            data = source._get_bytes(key)
            self._check_size(len(data))  # the object may have changed since the HEAD request
            return _temporary_copy(stack, data), key.rsplit("/", 1)[-1]
        if isinstance(source, FileSystemMedia):
            source = os.path.join(source.path, filename) if filename else source.path
        if isinstance(source, (str, os.PathLike)):
            path = os.fspath(source)
            if not os.path.isfile(path):
                raise FileNotFoundError(path)
            self._check_size(os.path.getsize(path))
            return path, filename or os.path.basename(path)
        raise TypeError(f"unsupported PDF source {type(source).__name__} (limit {limit} bytes)")

    def _check_size(self, size: int) -> None:
        """Refuse a file over the size limit."""
        if size > self.parameters.max_file_bytes:
            raise PdfRejected(f"file of {size} bytes is over the {self.parameters.max_file_bytes}-byte limit")

    def _page_numbers(self, path: str) -> list[int]:
        """Return the pages to read; refuse an encrypted or damaged file, or one with too many pages."""
        import pypdfium2  # noqa: PLC0415

        try:
            with pypdfium2.PdfDocument(path) as document:
                count = len(document)
        except pypdfium2.PdfiumError as error:
            raise PdfRejected(f"not a readable PDF (encrypted or damaged): {error}") from error
        if count > self.parameters.max_pages:
            raise PdfRejected(f"{count} pages is over the {self.parameters.max_pages}-page limit")
        if count == 0:
            raise PdfRejected("the PDF has no page")
        wanted = self.parameters.pages
        if wanted and max(wanted) > count:
            raise ValueError(f"page {max(wanted)} asked for, the PDF has {count}")
        return sorted(set(wanted)) if wanted else list(range(1, count + 1))

    # -- before the pages --------------------------------------------------------------------------------------

    def _prepare(self, stack: contextlib.ExitStack, path: str, logger: Any) -> PageContext:
        """Read the text layer, find each page's angle and each scan's script, and turn the turned pages upright."""
        import pypdfium2  # noqa: PLC0415

        numbers = self._page_numbers(path)
        seconds = self.parameters.page_parse_seconds
        layer = read_text_layer(path, numbers, seconds)
        for note in layer.notes:
            _log(logger, note)
        angles, scripts = self._angles_and_scripts(path, numbers, layer)
        upright = stack.enter_context(upright_copy(path, angles))
        if upright != path:
            layer = read_text_layer(upright, numbers, seconds)
        document = pypdfium2.PdfDocument(upright)
        stack.callback(document.close)
        language = _language(layer, numbers, scripts)
        return PageContext(upright, document, layer, language, len(document), angles, scripts, self.models,
                           self.parameters.max_page_pixels, _file_arabic_damage(layer))  # fmt: skip

    def _angles_and_scripts(self, path: str, numbers: list[int], layer: TextLayer) -> tuple[dict, dict]:
        """Return each page's text angle, and each scanned page's script."""
        import pypdfium2  # noqa: PLC0415

        angles, scripts = {}, {}
        with pypdfium2.PdfDocument(path) as document:
            for number in numbers:
                words = layer.words.get(number, [])
                if legible_chars(words) >= MIN_TEXT_CHARS:
                    angles[number] = page_text_angle(document, number)
                    continue
                page = document[number - 1]
                scale = render_scale(*page.get_size(), SCALE, self.parameters.max_page_pixels)
                image = page.render(scale=scale).to_pil()
                angles[number], scripts[number] = scan_angle_and_script(
                    image, self.models.ocr("latin"), self.models.ocr("arabic")
                )
        return angles, scripts

    # -- the pages ---------------------------------------------------------------------------------------------

    def _read_pages(self, context: PageContext, logger: Any, name: str) -> Iterator[PageResult]:
        """Yield each page's result; pages past the file's time budget are skipped, a page that fails is marked."""
        started = time.monotonic()
        for number in sorted(context.layer.words):
            page = context.document[number - 1]
            width, height = (round(value, 1) for value in page.get_size())
            if time.monotonic() - started > self.parameters.file_seconds:
                yield PageResult(number, "skipped", width, height, review_reasons=["file time budget exceeded"])
                continue
            page_started = time.monotonic()
            try:
                result = read_page(context, number)
            except Exception as error:  # noqa: BLE001 - one bad page must not lose the rest of the file
                _log(logger, f"{name} page {number}: failed: {error!r}", "error")
                yield PageResult(
                    number, "failed", width, height, review_reasons=[f"page failed: {type(error).__name__}"]
                )
                continue
            _log(logger, f"{name} page {number}: {result.kind}, {len(result.elements)} elements "
                         f"({time.monotonic() - page_started:.1f} s)")  # fmt: skip
            yield result

    # -- the cache ---------------------------------------------------------------------------------------------

    def _cache_path(self, sha: str) -> str | None:
        """Return the cache folder of a file read with these settings, None when the cache is off."""
        if not self.parameters.cache_dir:
            return None
        settings = {
            "code": code_version(),
            "models": self.models.pipeline(),
            "pages": self.parameters.pages or "all",
            "max_page_pixels": self.parameters.max_page_pixels,
            "page_parse_seconds": self.parameters.page_parse_seconds,
        }
        key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
        return os.path.join(self.parameters.cache_dir, sha[:2], sha, key)

    def _cache_read(self, sha: str) -> ExtractedDocument | None:
        """Return the cached result of a file, None when there is none or it cannot be read."""
        from qfpytoolbox.dataset import read_dataset  # noqa: PLC0415

        path = self._cache_path(sha)
        if path is None or not os.path.isdir(path):
            return None
        try:
            return read_dataset(ExtractedDocument, path)
        except (OSError, ValueError, KeyError, TypeError):  # a damaged entry is read again, not trusted
            return None

    def _cache_write(self, sha: str, document: ExtractedDocument) -> None:
        """Store a result in the cache."""
        from qfpytoolbox.dataset import write_dataset  # noqa: PLC0415

        path = self._cache_path(sha)
        if path is not None:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            write_dataset(path, document, overwrite=True)


def _temporary_copy(stack: contextlib.ExitStack, data: bytes) -> str:
    """Write bytes to a temporary PDF file removed when the stack closes; return its path."""
    handle, path = tempfile.mkstemp(suffix=".pdf")
    with os.fdopen(handle, "wb") as out:
        out.write(data)
    stack.callback(lambda: os.path.exists(path) and os.unlink(path))
    return path


def _file_arabic_damage(layer: TextLayer) -> ArabicDamage:
    """Return the Arabic damage of the text layer over every page read."""
    return sum((arabic_damage(word.text for word in words) for words in layer.words.values()), ArabicDamage())


def _language(layer: TextLayer, numbers: list[int], scripts: dict[int, str]) -> str:
    """Return ``arabic`` or ``latin`` from up to 20 pages' text; a file of scans only goes by their scripts."""
    if scripts and len(scripts) == len(numbers):
        return Counter(scripts.values()).most_common(1)[0][0]
    sample = numbers[:: max(1, math.ceil(len(numbers) / 20))]
    return "arabic" if _is_arabic("".join(w.text for n in sample for w in layer.words.get(n, []))) else "latin"
