"""The settings of a PDF extraction, as an :class:`~qfpytoolbox.parameters.iParameters` dataclass (JSON-backed)."""

from __future__ import annotations

from dataclasses import dataclass

from qfpytoolbox.parameters import iParameters

__all__ = ["DEFAULT_MAX_FILE_BYTES", "PdfExtractionParameters"]

DEFAULT_MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MiB


@dataclass
class PdfExtractionParameters(iParameters):
    """Settings of :func:`~qfpytoolbox.pdf.extract_pdf`; every limit refuses or flags, never truncates silently.

    Attributes
    ----------
    device:
        ``"auto"`` (CUDA when available), ``"cpu"`` or ``"cuda"``.
    pages:
        1-based page numbers to read; None reads every page.
    cache_dir:
        Folder of the result cache (one dataset per file and settings); None disables the cache.
    max_file_bytes:
        Larger files are refused before they are read or downloaded (5 MiB by default).
    max_pages:
        Files with more pages are refused.
    max_page_pixels:
        Cap on the pixels of one page render; a larger page is rendered at a lower resolution and flagged.
    layout_model:
        ``"heron"`` (default) or ``"egret"``.
    page_parse_seconds:
        Time limit of the text-layer parser on one page; a slower page is tried once more with three times the
        limit, then read with pdfium.
    file_seconds:
        Time budget of one file; pages not reached in time are marked ``skipped`` and the result is not cached.
    """

    device: str = "auto"
    pages: list[int] | None = None
    cache_dir: str | None = None
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    max_pages: int = 2000
    max_page_pixels: int = 40_000_000
    layout_model: str = "heron"
    page_parse_seconds: float = 30.0
    file_seconds: float = 3600.0

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError(f"device must be 'auto', 'cpu' or 'cuda', got {self.device!r}")
        if self.layout_model not in ("heron", "egret"):
            raise ValueError(f"layout_model must be 'heron' or 'egret', got {self.layout_model!r}")
        for name in ("max_file_bytes", "max_pages", "max_page_pixels", "page_parse_seconds", "file_seconds"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.pages is not None and (not self.pages or min(self.pages) < 1):
            raise ValueError("pages must be None or a non-empty list of 1-based page numbers")
