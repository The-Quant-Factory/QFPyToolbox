"""qfpytoolbox.llmeval: a scripted model and a small search engine, no network."""

from __future__ import annotations

import json

import pytest

from qfpytoolbox.llmeval import (
    ChatReply,
    DecisionCase,
    ModelCapability,
    OpenAIChatClient,
    ToolCall,
    TranslationCase,
    decision_verdicts,
    language_code,
    needs_translation,
    run_decision,
    run_until_failure,
    score_translations,
    script_share,
    translate_cases,
    translation_verdicts,
    written_in,
)
from qfpytoolbox.parameters import read_parameters, write_parameters

ARABIC_PAGE = "q-p5"  # the only place holding the answer, written in Arabic
PASSAGES = {
    "q-p5": "المسافة إلى أقرب مركز صحي بالكيلومتر",
    "r-p8": "distance moyenne des douars aux équipements",
}


def search(text, translations):
    """Words only: a passage is a hit when it shares a word with the text or a translation."""
    queries = [text, *translations]
    words = {w for q in queries for w in q.split()}
    return [pid for pid, passage in PASSAGES.items() if words & set(passage.split())]


class Scripted:
    """A model that gives the replies it was given, in order, and keeps what it was sent."""

    def __init__(self, replies, model="scripted-1"):
        self.replies, self.model, self.sent = list(replies), model, []

    def complete(self, messages, tools=None):
        self.sent.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def search_call(text, translations=(), call_id="c1"):
    arguments = {"text": text, "translations": [{"language": c, "text": t} for c, t in translations]}
    return ChatReply(tool_calls=[ToolCall(call_id, "search_documents", json.dumps(arguments, ensure_ascii=False))])


# --- languages ---------------------------------------------------------------------------------------


def test_names_codes_and_tags_give_the_code():
    for label, code in [("ar", "ar"), ("Arabic", "ar"), ("arabe", "ar"), ("العربية", "ar"), ("fr-FR", "fr")]:
        assert language_code(label) == code
    assert language_code("Klingon") is None and language_code(None) is None


def test_the_script_tells_arabic_from_french_not_french_from_english():
    assert script_share("مركز صحي", "ar") == 1.0 and script_share("centre de santé", "ar") == 0.0
    assert written_in("centre de santé", ["fr", "ar"]) == "fr"
    assert written_in("health centre", ["fr", "en"]) == "fr"  # same script: the first listed
    assert written_in("2024", ["fr", "ar"]) is None


# --- can translate -----------------------------------------------------------------------------------

CASE = TranslationCase("N38", "fr", "ar", "distance centre de santé", (ARABIC_PAGE,), reference="مركز صحي")
FOUND_ALONE = TranslationCase("Q01", "fr", "ar", "distance moyenne", ("r-p8",), reference="المسافة")


def test_a_translation_that_finds_the_arabic_page_makes_a_yes():
    model = Scripted([ChatReply(text="المسافة إلى مركز صحي"), ChatReply(text="المسافة المتوسطة")])
    results = translate_cases(model, [CASE, FOUND_ALONE])
    assert "French" in model.sent[0][0]["content"] and "Arabic" in model.sent[0][0]["content"]
    scores = score_translations([CASE, FOUND_ALONE], results, search)
    assert (scores[0].alone, scores[0].reference, scores[0].model) == (None, 1, 1)
    assert translation_verdicts(scores)["fr>ar"].verdict == "not measured"  # 1 decisive case, 3 needed
    verdict = translation_verdicts(scores, min_decisive=1)["fr>ar"]
    assert (verdict.decisive, verdict.model_found, verdict.lost, verdict.verdict) == (1, 1, [], "yes")


def test_a_translation_in_the_wrong_script_is_dropped_and_makes_a_no():
    model = Scripted([ChatReply(text="Let me think: distance to the clinic")])
    scores = score_translations([CASE], translate_cases(model, [CASE]), search)
    assert scores[0].kept is False and scores[0].model is None
    assert translation_verdicts(scores, min_decisive=1)["fr>ar"].verdict == "no"


def test_a_failed_call_is_a_result_and_a_pair_with_no_decisive_case_is_not_measured():
    model = Scripted([RuntimeError("HTTP 503")])
    results = translate_cases(model, [FOUND_ALONE])
    assert results[0].error == "HTTP 503"
    assert translation_verdicts(score_translations([FOUND_ALONE], results, search))["fr>ar"].verdict == "not measured"


# --- decides to translate ------------------------------------------------------------------------------

DCASE = DecisionCase("X3", "Quelle distance au centre de santé ?", "fr", "ar", ("fr", "ar"), (ARABIC_PAGE,))


def tool(text, translations):
    hits = search(text, [t for _, t in translations])
    return hits, {"passages": [{"id": h, "text": PASSAGES[h]} for h in hits]}


def test_a_model_that_adds_the_arabic_translation_decides():
    model = Scripted(
        [search_call("distance centre de santé"), search_call("centre de santé", [("Arabic", "مركز صحي")], "c2")]
        + [ChatReply(text="Selon q-p5 ...")]
    )
    run = run_decision(model, DCASE, tool)
    assert [(s.written, s.translations) for s in run.searches] == [("fr", []), ("fr", ["ar"])]
    assert run.searched("ar") and run.found(DCASE.expected) and run.answer == "Selon q-p5 ..."
    tool_message = model.sent[-1][-1]
    assert tool_message["role"] == "tool" and "q-p5" in tool_message["content"]


def test_a_model_that_stays_in_french_does_not_decide():
    model = Scripted([search_call("distance moyenne douars"), ChatReply(text="Selon r-p8 ...")])
    run = run_decision(model, DCASE, tool)
    assert not run.searched("ar") and not run.found(DCASE.expected)
    assert decision_verdicts([DCASE], [run])["fr>ar"] == {"runs": 1, "searched_target": 0, "verdict": "no"}


def test_cases_run_one_at_a_time_and_stop_at_the_first_failure():
    second = DecisionCase("X4", "Et la distance ?", "fr", "ar", ("fr", "ar"), (ARABIC_PAGE,))
    model = Scripted([search_call("distance moyenne"), ChatReply(text="r-p8")])
    runs = run_until_failure(model, [DCASE, second], tool)
    assert [r.case_id for r in runs] == ["X3"]  # X4 never asked


def test_a_model_that_never_answers_stops_at_the_turn_limit():
    model = Scripted([search_call("distance") for _ in range(3)])
    run = run_decision(model, DCASE, tool, max_turns=3)
    assert run.error == "no answer after 3 turns" and len(run.searches) == 3


# --- the model's entry -------------------------------------------------------------------------------


def test_the_entry_says_when_something_else_must_translate(tmp_path):
    sonnet = ModelCapability("claude-sonnet-5-5", {"fr>ar": "yes", "ar>fr": "not measured"}, {"fr>ar": "no"})
    gpt = ModelCapability("gpt-6.1-sol", {"fr>ar": "yes"}, {"fr>ar": "yes"}, measured="report.md, 2026-12-14")
    assert needs_translation(sonnet, "fr>ar") and not needs_translation(gpt, "fr>ar")
    assert needs_translation(gpt, "ar>fr") and needs_translation(None, "fr>ar")
    path = str(tmp_path / "gpt.json")
    write_parameters(path, gpt)
    assert read_parameters(ModelCapability, str(tmp_path), "gpt.json") == gpt


def test_the_entry_refuses_an_unknown_verdict_or_pair():
    with pytest.raises(ValueError, match="must be one of"):
        ModelCapability("m", {"fr>ar": "maybe"})
    with pytest.raises(ValueError, match="source>target"):
        ModelCapability("m", {"fr": "yes"})


def test_the_client_never_shows_its_key():
    client = OpenAIChatClient("https://gateway.example/", "model-x", key="sk-secret")
    assert "sk-secret" not in repr(client) and client.url == "https://gateway.example"


def test_the_client_sends_the_chat_request_and_reads_the_reply(monkeypatch):
    """A local server stands in for the gateway; no network."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen = {}

    class Gateway(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            seen["path"], seen["auth"] = self.path, self.headers["Authorization"]
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            message = {"content": "", "tool_calls": [{"id": "c1", "function": {"name": "search_documents"}}]}
            body = {"model": "served-x", "choices": [{"message": message}], "usage": {"prompt_tokens": 5}}
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Gateway)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("http_proxy", raising=False)
    try:
        client = OpenAIChatClient(f"http://127.0.0.1:{server.server_port}", "model-x", key="k", extra={"seed": 1})
        reply = client.complete([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])
    finally:
        server.shutdown()
    assert seen["path"] == "/v1/chat/completions" and seen["auth"] == "Bearer k"
    assert seen["body"]["model"] == "model-x" and seen["body"]["seed"] == 1 and seen["body"]["tools"]
    assert reply.model == "served-x" and reply.usage == {"prompt_tokens": 5}
    assert reply.tool_calls[0].name == "search_documents" and reply.tool_calls[0].arguments == "{}"
