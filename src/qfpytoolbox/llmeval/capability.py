"""One model's entry in a model map: per language pair, can it translate, does it decide to.

Keyed by the exact model id (``claude-sonnet-5-5``, never a family): two models of one family may
differ. A pair never measured is ``"not measured"``, not ``"no"``. The entry is an ``iParameters``, so
:func:`~qfpytoolbox.parameters.write_parameters` and :func:`~qfpytoolbox.parameters.read_parameters`
store it as JSON.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from qfpytoolbox.parameters import iParameters

__all__ = ["ModelCapability", "needs_translation"]

VERDICTS = ("yes", "no", "not measured")


@dataclass
class ModelCapability(iParameters):
    model: str
    translates: dict[str, str] = field(default_factory=dict)  # "fr>ar" -> "yes" | "no" | "not measured"
    decides: dict[str, str] = field(default_factory=dict)
    measured: str = ""  # where and when: a report's path, the date, the number of runs

    def __post_init__(self) -> None:
        for name, verdicts in (("translates", self.translates), ("decides", self.decides)):
            for pair, verdict in verdicts.items():
                if verdict not in VERDICTS:
                    raise ValueError(f"{self.model}: {name}[{pair!r}] must be one of {VERDICTS}, not {verdict!r}")
                if pair.count(">") != 1:
                    raise ValueError(f"{self.model}: {name} pair {pair!r} must read 'source>target'")


def needs_translation(entry: ModelCapability | None, pair: str) -> bool:
    """Whether something other than the model must translate searches for this pair: unless the model is
    measured as both translating and deciding to, it does. An unknown model needs it."""
    if entry is None:
        return True
    return not (entry.translates.get(pair) == "yes" and entry.decides.get(pair) == "yes")
