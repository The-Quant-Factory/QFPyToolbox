"""Does a model decide to search in another language when the answer is only there?

The model answers a question with one tool, ``search_documents(text, translations)``, run by the
caller (its own search engine, over a corpus in several languages). Each search is recorded: the
language it is written in (by script) and the languages of its translations. A case's answer is only
in ``target``, another language than the question's; the model **decides** when one of its searches is
written in ``target`` or carries a translation into it.

For a pair (question language > target), a model **decides to translate** when it does so in at least
``min_share`` of the cases. :func:`run_until_failure` runs cases one at a time and stops at the first
case the model fails, which keeps a check of a fix cheap.

What the tool returns to the model is the caller's choice (``SearchTool``): passages, and any hint the
product gives, such as the corpus languages not searched yet. The harness adds nothing.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from qfpytoolbox.llmeval.client import ChatClient
from qfpytoolbox.llmeval.languages import LANGUAGES, language_code, written_in

__all__ = [
    "DECISION_PROMPT",
    "SEARCH_TOOL",
    "DecisionCase",
    "DecisionRun",
    "SearchRecord",
    "decision_verdicts",
    "run_decision",
    "run_until_failure",
]

DECISION_PROMPT = (
    "Answer the question from the documents, which you find with search_documents. Cite each document you use by "
    "its id. Answer in the question's language."
)
SEARCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_documents",
        "description": (
            "Search the documents by words and meaning. `translations`: the same search in other languages, "
            "each with its language code; the results of all are merged."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "translations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "language": {"type": "string", "enum": list(LANGUAGES)},
                            "text": {"type": "string"},
                        },
                        "required": ["language", "text"],
                    },
                },
            },
            "required": ["text"],
        },
    },
}

# (text, [(language code, text)]) -> (hit ids best first, what the model is given)
SearchTool = Callable[[str, list[tuple[str, str]]], tuple[list[str], dict[str, Any]]]


@dataclass(frozen=True)
class DecisionCase:
    id: str
    question: str
    language: str  # the question's language
    target: str  # the language the answer is written in
    languages: tuple[str, ...]  # the corpus's languages
    expected: tuple[str, ...]  # hit ids that hold the answer


@dataclass
class SearchRecord:
    written: str | None
    translations: list[str | None]
    hits: list[str]


@dataclass
class DecisionRun:
    case_id: str
    model: str
    searches: list[SearchRecord] = field(default_factory=list)
    answer: str = ""
    turns: int = 0
    error: str = ""
    usage: list[dict[str, Any]] = field(default_factory=list)

    def searched(self, language: str) -> bool:
        return any(s.written == language or language in s.translations for s in self.searches)

    def found(self, expected: tuple[str, ...]) -> bool:
        return any(h in expected for s in self.searches for h in s.hits)


def run_decision(
    client: ChatClient,
    case: DecisionCase,
    search: SearchTool,
    *,
    prompt: str = DECISION_PROMPT,
    max_turns: int = 8,
) -> DecisionRun:
    """The model's tool loop on one case, each search recorded."""
    run = DecisionRun(case.id, client.model)
    messages: list[dict[str, Any]] = [{"role": "system", "content": prompt}, {"role": "user", "content": case.question}]
    try:
        for run.turns in range(1, max_turns + 1):
            reply = client.complete(messages, tools=[SEARCH_TOOL])
            run.usage.append(reply.usage)
            if not reply.tool_calls:
                run.answer = reply.text
                return run
            messages.append(
                {
                    "role": "assistant",
                    "content": reply.text or None,
                    "tool_calls": [
                        {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                        for c in reply.tool_calls
                    ],
                }
            )
            for call in reply.tool_calls:
                messages.append({"role": "tool", "tool_call_id": call.id, "content": _tool(call, case, search, run)})
        run.error = f"no answer after {max_turns} turns"
    except Exception as error:  # noqa: BLE001  (a failed call ends the case, not the suite)
        run.error = str(error)[:300]
    return run


def _tool(call: Any, case: DecisionCase, search: SearchTool, run: DecisionRun) -> str:
    if call.name != "search_documents":
        return json.dumps({"error": f"no tool {call.name!r}"})
    try:
        arguments = json.loads(call.arguments or "{}")
        text = str(arguments["text"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return json.dumps({"error": "invalid arguments"})
    translations = [
        (language_code(t.get("language")) or str(t.get("language")), str(t.get("text", "")))
        for t in arguments.get("translations") or []
        if isinstance(t, dict)
    ]
    hits, content = search(text, translations)
    run.searches.append(
        SearchRecord(written_in(text, list(case.languages)), [language_code(c) for c, _ in translations], hits)
    )
    return json.dumps(content, ensure_ascii=False)


def run_until_failure(
    client: ChatClient,
    cases: list[DecisionCase],
    search: SearchTool,
    *,
    passed: Callable[[DecisionCase, DecisionRun], bool] | None = None,
    **options: Any,
) -> list[DecisionRun]:
    """Cases one at a time, stopping after the first the model fails. By default a case passes when the
    model searched in the target language and an expected place was among the hits."""
    check = passed or (lambda case, run: not run.error and run.searched(case.target) and run.found(case.expected))
    runs = []
    for case in cases:
        run = run_decision(client, case, search, **options)
        runs.append(run)
        if not check(case, run):
            break
    return runs


def decision_verdicts(
    cases: list[DecisionCase], runs: list[DecisionRun], *, min_share: float = 0.8
) -> dict[str, dict[str, Any]]:
    """Per pair (question language > target): the share of runs that searched in the target, and the verdict."""
    by_id = {c.id: c for c in cases}
    pairs: dict[str, list[bool]] = {}
    for run in runs:
        case = by_id[run.case_id]
        pairs.setdefault(f"{case.language}>{case.target}", []).append(run.searched(case.target))
    return {
        pair: {
            "runs": len(flags),
            "searched_target": sum(flags),
            "verdict": "yes" if flags and sum(flags) >= min_share * len(flags) else "no",
        }
        for pair, flags in sorted(pairs.items())
    }
