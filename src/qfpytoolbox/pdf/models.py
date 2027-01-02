"""The models the extraction uses, each pinned to a reviewed revision, and the machine's CPU budget.

Every model is loaded from the Hugging Face Hub at a fixed commit, so the same PDF gives the same result until the
pins are changed on purpose; the pins are part of the result cache's key. Weights load as safetensors and no model
runs code of its own (no ``trust_remote_code``). Set ``HF_HUB_OFFLINE=1`` once the models are cached to forbid any
download.

The thread budget follows the CPUs this process may use (affinity, then the container's quota), one thread a
physical core: two threads on one core slow the layout model down. ``QFPYTOOLBOX_PDF_THREADS`` overrides it.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "FIGURE_CLASSIFIER",
    "LAYOUT_MODELS",
    "TABLE_STRUCTURE",
    "PdfModels",
    "PinnedModel",
    "cpu_budget",
    "resolve_device",
]


@dataclass(frozen=True)
class PinnedModel:
    """A Hugging Face model at a fixed commit."""

    name: str
    revision: str

    def describe(self) -> str:
        """Return ``name@revision`` (short revision), as recorded in a result's pipeline."""
        return f"{self.name}@{self.revision[:12]}"


LAYOUT_MODELS = {
    "heron": PinnedModel("docling-project/docling-layout-heron", "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8"),
    "egret": PinnedModel("docling-project/docling-layout-egret-medium", "77ede7cc7bed96d853c58f319734803d6ea2ea5c"),
}
FIGURE_CLASSIFIER = PinnedModel(
    "docling-project/DocumentFigureClassifier-v2.5", "f859dfbff5c9916cd996942d4b0db7fa25808220"
)
TABLE_STRUCTURE = PinnedModel(
    "microsoft/table-transformer-structure-recognition-v1.1-all", "7587a7ef111d9dcbf8ac695f1376ab7014340a0c"
)


def resolve_device(device: str) -> str:
    """Return ``"cuda"`` or ``"cpu"``: ``"auto"`` picks CUDA when torch can use it."""
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError(f"device must be 'auto', 'cpu' or 'cuda', got {device!r}")
    if device != "auto":
        return device
    import torch  # noqa: PLC0415

    return "cuda" if torch.cuda.is_available() else "cpu"


def _read_system_file(path: str) -> str | None:
    """Return a small system file's text, or None when it cannot be read."""
    try:
        with open(path, encoding="ascii") as handle:
            return handle.read()
    except OSError:
        return None


def _container_quota() -> int | None:
    """Return the container's CPU quota in CPUs (cgroup v2, else v1), or None when unlimited."""
    text = _read_system_file("/sys/fs/cgroup/cpu.max")
    if text:
        quota, _, period = text.strip().partition(" ")
        return max(1, math.ceil(int(quota) / int(period))) if quota != "max" and period else None
    quota = _read_system_file("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    period = _read_system_file("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if quota and period and int(quota) > 0:
        return max(1, math.ceil(int(quota) / int(period)))
    return None


def _threads_per_core() -> int:
    """Return the hardware threads per physical core (2 with hyper-threading), 1 when unknown."""
    text = _read_system_file("/proc/cpuinfo")
    if not text:
        return 1
    logical, cores, physical = 0, set(), None
    for line in text.splitlines():
        key, _, value = (part.strip() for part in line.partition(":"))
        if key == "processor":
            logical += 1
        elif key == "physical id":
            physical = value
        elif key == "core id":
            cores.add((physical, value))
    return max(1, round(logical / len(cores))) if cores and logical else 1


def cpu_budget() -> int:
    """Return how many threads the models may use: ``QFPYTOOLBOX_PDF_THREADS``, else one per usable physical core."""
    override = os.environ.get("QFPYTOOLBOX_PDF_THREADS")
    if override:
        return max(1, int(override))
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    quota = _container_quota()
    if quota:
        cpus = min(cpus, quota)
    return max(1, cpus // _threads_per_core())


@dataclass
class PdfModels:
    """The models of one extractor, loaded once on first use and kept for every file."""

    device: str
    layout: PinnedModel
    layout_runner: Any = None  # a LayoutRunner (layout.py): the layout model run elsewhere
    threads: int = field(default_factory=cpu_budget)
    _loaded: dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        """Give torch the thread budget."""
        import torch  # noqa: PLC0415

        torch.set_num_threads(self.threads)

    def layout_detector(self):
        """Return the layout detector (layout model and figure classifier)."""
        if "layout" not in self._loaded:
            from qfpytoolbox.pdf.layout import LayoutDetector  # noqa: PLC0415

            self._loaded["layout"] = LayoutDetector(
                self.layout, FIGURE_CLASSIFIER, self.device, runner=self.layout_runner
            )
        return self._loaded["layout"]

    def table_structure(self):
        """Return the table structure model (Table Transformer)."""
        if "tables" not in self._loaded:
            from qfpytoolbox.pdf.tables import TableStructureModel  # noqa: PLC0415

            self._loaded["tables"] = TableStructureModel(TABLE_STRUCTURE, self.device)
        return self._loaded["tables"]

    def ocr(self, script: str):
        """Return the OCR engine of a script (``"latin"`` or ``"arabic"``)."""
        key = f"ocr-{script}"
        if key not in self._loaded:
            from qfpytoolbox.pdf.ocr import OcrEngine  # noqa: PLC0415

            self._loaded[key] = OcrEngine(
                script, self.threads, digits_reader=self.ocr("latin") if script == "arabic" else None
            )
        return self._loaded[key]

    def pipeline(self) -> dict[str, str]:
        """Return what produced a result: device and each model with its pinned revision."""
        return {
            "device": self.device,
            "layout": self.layout.describe(),
            "figure_classifier": FIGURE_CLASSIFIER.describe(),
            "table_structure": TABLE_STRUCTURE.describe(),
            "ocr": "RapidOCR (PP-OCR); EasyOCR English for Arabic digits",
            **({"layout_runner": self.layout_runner.name} if self.layout_runner is not None else {}),
        }
