"""Language codes, the names a model may write for them, and the script each is written in.

A model labels a language with a code (``"ar"``), a tagged code (``"ar-MA"``) or a name
(``"Arabic"``, ``"arabe"``, ``"العربية"``). :func:`language_code` turns any of these into the code.
:func:`script_share` and :func:`written_in` read a text's script, which tells Arabic from Latin-script
languages, but not French from English: those share a script.
"""

from __future__ import annotations

import re
import unicodedata

__all__ = [
    "LANGUAGES",
    "SCRIPTS",
    "language_code",
    "script_of",
    "script_share",
    "written_in",
]

# code -> (script, names accepted for it: lower case, in English, in French and in the language itself)
LANGUAGES: dict[str, tuple[str, tuple[str, ...]]] = {
    "ar": ("arabic", ("arabic", "arabe", "العربية", "عربي", "عربية")),
    "fr": ("latin", ("french", "français", "francais", "française", "francaise")),
    "en": ("latin", ("english", "anglais")),
    "es": ("latin", ("spanish", "espagnol", "español", "espanol")),
    "de": ("latin", ("german", "allemand", "deutsch")),
    "it": ("latin", ("italian", "italien", "italiano")),
    "pt": ("latin", ("portuguese", "portugais", "português", "portugues")),
    "zgh": ("tifinagh", ("amazigh", "tamazight", "berber", "berbère", "berbere", "ⵜⴰⵎⴰⵣⵉⵖⵜ")),
}

# script -> the letters that belong to it (digits and punctuation belong to none)
SCRIPTS: dict[str, re.Pattern[str]] = {
    "arabic": re.compile(r"[ؠ-يٱ-ۓݐ-ݿﭐ-﷿ﹰ-ﻼ]"),
    "latin": re.compile(r"[A-Za-zÀ-ɏ]"),
    "tifinagh": re.compile(r"[ⴰ-⵿]"),
}


def _key(label: str) -> str:
    return unicodedata.normalize("NFC", label).strip().lower()


_BY_LABEL = {_key(name): code for code, (_, names) in LANGUAGES.items() for name in (code, *names)}


def language_code(label: object) -> str | None:
    """The code of a language as written: a code, a tagged code (``fr-FR``, ``ar_MA``) or a name.
    ``None`` when it is not in :data:`LANGUAGES`."""
    if not isinstance(label, str):
        return None
    key = _key(label)
    if key in _BY_LABEL:
        return _BY_LABEL[key]
    base = key.replace("_", "-").split("-", 1)[0]
    return base if base in LANGUAGES else None


def script_of(language: str) -> str:
    """The script a language code is written in."""
    return LANGUAGES[language][0]


def script_share(text: str, language: str) -> float:
    """The share of the text's letters written in the language's script (0 when it has no letters)."""
    counts = {script: len(pattern.findall(text)) for script, pattern in SCRIPTS.items()}
    total = sum(counts.values())
    return counts[script_of(language)] / total if total else 0.0


def written_in(text: str, candidates: list[str]) -> str | None:
    """The candidate language whose script holds most of the text's letters; among candidates of the
    same script, the first one listed. ``None`` when the text has no letters."""
    best, best_share = None, 0.0
    for code in candidates:
        share = script_share(text, code)
        if share > best_share:
            best, best_share = code, share
    return best
