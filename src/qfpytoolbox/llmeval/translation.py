"""Can a model translate a search? Measured by retrieval, with no document given to the model.

Each case is a search text in a source language, the target language, the places (hit ids) that
answer it, and optionally a reference translation written by a person. The model translates the text;
the caller's search engine is then asked with the text alone, with the reference, and with the model's
translation (as one search with ``translations``). A translation is good when it brings an expected
place into the first ``top`` hits.

A case is **decisive** when the text alone misses its places and the reference finds them: only those
cases tell a model that can translate from one that can't. For a language pair, a model **can
translate** when, on the decisive cases, it finds at least ``min_share`` of what the reference finds and
loses no case that the text alone found. A pair with fewer than ``min_decisive`` decisive cases is
``"not measured"``: too few to tell.

A translation not written in the target language's script (under ``script_min`` of its letters) is
dropped, as a search would drop it: one model wrote its reasoning before the Arabic.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from qfpytoolbox.llmeval.client import ChatClient
from qfpytoolbox.llmeval.languages import LANGUAGES, script_share

__all__ = [
    "TRANSLATION_PROMPT",
    "PairVerdict",
    "TranslationCase",
    "TranslationResult",
    "TranslationScore",
    "score_translations",
    "translate_cases",
    "translation_verdicts",
]

TRANSLATION_PROMPT = (
    "You translate search queries for a document search engine{context}. Translate the query from {source} into "
    "{target}. Keep numbers, years and codes as they are. Use the words a {target} document on the subject would "
    "use. Reply with the translation only, on one line."
)
NAMES = {"ar": "Arabic", "fr": "French", "en": "English", "es": "Spanish", "de": "German", "it": "Italian"}
NAMES |= {"pt": "Portuguese", "zgh": "Standard Moroccan Tamazight"}

Search = Callable[[str, list[str]], list[str]]  # (text, translations) -> hit ids, best first


@dataclass(frozen=True)
class TranslationCase:
    id: str
    source: str  # language code
    target: str
    text: str
    expected: tuple[str, ...]  # hit ids that answer the search
    reference: str | None = None  # a person's translation, if any


@dataclass
class TranslationResult:
    case_id: str
    model: str
    translation: str = ""
    seconds: float = 0.0
    usage: dict[str, Any] = field(default_factory=dict)
    error: str = ""


@dataclass
class TranslationScore:
    case_id: str
    pair: str  # "fr>ar"
    alone: int | None  # rank of the first expected place, or None beyond `top`
    reference: int | None
    model: int | None
    script: float  # share of the translation's letters in the target script
    kept: bool  # False: the translation failed the script check and was not searched


@dataclass
class PairVerdict:
    pair: str
    decisive: int
    reference_found: int
    model_found: int
    lost: list[str]
    verdict: str  # "yes", "no" or "not measured"


def translate_cases(
    client: ChatClient, cases: list[TranslationCase], *, prompt: str = TRANSLATION_PROMPT, context: str = ""
) -> list[TranslationResult]:
    """One call per case. ``context`` names the documents, e.g. " over Moroccan official statistics"."""
    out = []
    for case in cases:
        for code in (case.source, case.target):
            if code not in LANGUAGES:
                raise ValueError(f"{case.id}: unknown language {code!r}")
        system = prompt.format(context=context, source=NAMES[case.source], target=NAMES[case.target])
        result = TranslationResult(case.id, client.model)
        try:
            reply = client.complete([{"role": "system", "content": system}, {"role": "user", "content": case.text}])
            result.translation, result.seconds, result.usage = reply.text, reply.seconds, reply.usage
        except Exception as error:  # noqa: BLE001  (one failed call is a result, not a stop)
            result.error = str(error)[:300]
        out.append(result)
    return out


def _rank(hits: list[str], expected: tuple[str, ...], top: int) -> int | None:
    return next((i for i, h in enumerate(hits[:top], 1) if h in expected), None)


def score_translations(
    cases: list[TranslationCase],
    results: list[TranslationResult],
    search: Search,
    *,
    top: int = 10,
    script_min: float = 0.8,
) -> list[TranslationScore]:
    """Each case's rank alone, with its reference and with the model's translation."""
    by_id = {r.case_id: r for r in results}
    scores = []
    for case in cases:
        alone = _rank(search(case.text, []), case.expected, top)
        reference = _rank(search(case.text, [case.reference]), case.expected, top) if case.reference else None
        result = by_id.get(case.id)
        translation = result.translation if result and not result.error else ""
        share = script_share(translation, case.target) if translation else 0.0
        kept = share >= script_min
        model = _rank(search(case.text, [translation]), case.expected, top) if kept else alone
        scores.append(
            TranslationScore(case.id, f"{case.source}>{case.target}", alone, reference, model, round(share, 3), kept)
        )
    return scores


def translation_verdicts(
    scores: list[TranslationScore], *, min_share: float = 0.8, min_decisive: int = 3
) -> dict[str, PairVerdict]:
    """Per language pair: can the model translate? See the module's description."""
    out = {}
    for pair in sorted({s.pair for s in scores}):
        rows = [s for s in scores if s.pair == pair]
        decisive = [s for s in rows if s.alone is None and s.reference is not None]
        lost = [s.case_id for s in rows if s.alone is not None and s.model is None]
        ref_found = len(decisive)
        found = sum(s.model is not None for s in decisive)
        if len(decisive) < max(1, min_decisive):
            verdict = "not measured"
        else:
            verdict = "yes" if found >= math.ceil(min_share * ref_found) and not lost else "no"
        out[pair] = PairVerdict(pair, len(decisive), ref_found, found, lost, verdict)
    return out
