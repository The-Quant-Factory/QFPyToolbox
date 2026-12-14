"""Measures of what a language model can do in a product, starting with translation for search.

Two capabilities, measured apart:

- **can translate** (:mod:`~qfpytoolbox.llmeval.translation`): the model translates a search into another
  language well enough that the product's search engine finds the answer;
- **decides to translate** (:mod:`~qfpytoolbox.llmeval.decision`): answering a question with a search tool,
  the model searches in the language the answer is written in.

Results go to a per-model entry (:class:`~qfpytoolbox.llmeval.capability.ModelCapability`). Models are
reached through any OpenAI-compatible endpoint (:class:`~qfpytoolbox.llmeval.client.OpenAIChatClient`). The
search engine, the cases and the documents are the caller's: nothing here is tied to one product.
Standard library only.
"""

from __future__ import annotations

from qfpytoolbox.llmeval.capability import ModelCapability, needs_translation
from qfpytoolbox.llmeval.client import ChatClient, ChatReply, OpenAIChatClient, ToolCall
from qfpytoolbox.llmeval.decision import (
    DECISION_PROMPT,
    SEARCH_TOOL,
    DecisionCase,
    DecisionRun,
    SearchRecord,
    decision_verdicts,
    run_decision,
    run_until_failure,
)
from qfpytoolbox.llmeval.languages import LANGUAGES, language_code, script_share, written_in
from qfpytoolbox.llmeval.translation import (
    TRANSLATION_PROMPT,
    PairVerdict,
    TranslationCase,
    TranslationResult,
    TranslationScore,
    score_translations,
    translate_cases,
    translation_verdicts,
)

__all__ = [
    "ChatClient",
    "ChatReply",
    "DECISION_PROMPT",
    "DecisionCase",
    "DecisionRun",
    "LANGUAGES",
    "ModelCapability",
    "OpenAIChatClient",
    "PairVerdict",
    "SEARCH_TOOL",
    "SearchRecord",
    "TRANSLATION_PROMPT",
    "ToolCall",
    "TranslationCase",
    "TranslationResult",
    "TranslationScore",
    "decision_verdicts",
    "language_code",
    "needs_translation",
    "run_decision",
    "run_until_failure",
    "score_translations",
    "script_share",
    "translate_cases",
    "translation_verdicts",
    "written_in",
]
