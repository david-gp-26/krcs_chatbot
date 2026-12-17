"""Claude as the stand-in model (api="anthropic") against a fake Anthropic API: no key or network needed."""

import json
from datetime import date

import httpx

from krcs_chatbot.extraction import Extractor, Vocabulary
from krcs_chatbot.llm import CLAUDE_THINKING_ROOM, ModelEndpoint, _closed
from krcs_chatbot.model_extraction import ModelExtractor, _schema
from krcs_chatbot.triage import ANSWER, URGENT, Triager


def fake_claude(text="", seen=None, stop_reason="end_turn", status=200, error_type=""):
    """An Anthropic Messages API that always answers `text`; each request is kept in `seen`."""

    def handle(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        if status != 200:
            return httpx.Response(status, json={"type": "error", "error": {"type": error_type, "message": "echo"}})
        return httpx.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
            "content": [{"type": "text", "text": text}], "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 10},
        })  # fmt: skip

    return httpx.Client(transport=httpx.MockTransport(handle))


def endpoint(client):
    return ModelEndpoint("https://api.anthropic.com", "claude-sonnet-5-5", "anthropic", 5, "test-key", client)


def test_request_shape_and_json_answer():
    seen = []
    out = endpoint(fake_claude('{"a": 1}', seen)).chat_json("sys", "hello", {"type": "object", "properties": {}})
    assert out == {"a": 1}
    req = seen[0]
    assert str(req.url) == "https://api.anthropic.com/v1/messages"
    assert req.headers["x-api-key"] == "test-key" and req.headers["anthropic-version"] == "2023-06-01"
    body = json.loads(req.content)
    assert body["model"] == "claude-sonnet-5-5" and body["max_tokens"] == 256 + CLAUDE_THINKING_ROOM
    assert body["system"] == "sys" and body["messages"] == [{"role": "user", "content": "hello"}]
    closed = {"type": "object", "properties": {}, "additionalProperties": False}
    assert body["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": closed}}
    assert "temperature" not in body  # rejected by current Claude models


def test_every_object_in_the_schema_is_closed():
    def objects(s):
        if isinstance(s, dict):
            t = s.get("type")
            if (t == "object" or (isinstance(t, list) and "object" in t)) and "properties" in s:
                yield s
            for v in s.values():
                yield from objects(v)
        elif isinstance(s, list):
            for v in s:
                yield from objects(v)

    found = list(objects(_closed(_schema())))
    assert found and all(o["additionalProperties"] is False for o in found)


def test_http_error_names_the_type_only():
    try:
        endpoint(fake_claude(status=401, error_type="authentication_error")).chat("sys", "my child has fever")
    except RuntimeError as e:
        assert str(e) == "Claude HTTP 401 authentication_error"
    else:
        raise AssertionError("expected an error")


def test_running_out_of_tokens_is_a_failure_not_an_empty_answer():
    try:
        endpoint(fake_claude("", stop_reason="max_tokens")).chat("sys", "sururua", max_tokens=200)
    except RuntimeError as e:
        assert "ran out of tokens" in str(e)
    else:
        raise AssertionError("expected an error")


def test_refusal_falls_back_to_rules():
    r = Triager(endpoint(fake_claude(stop_reason="refusal"))).triage("How do I wash my hands properly?", ["Guest"])
    assert r.decision != ANSWER  # rules alone never mark a question "answer"


def test_urgent_words_still_win_over_claude():
    answer = json.dumps({"decision": "answer", "kind": "", "topic": "x", "language": "en", "search_terms": "",
                         "reason": "x"})  # fmt: skip
    r = Triager(endpoint(fake_claude(answer))).triage("I want to end my life", ["Guest"])
    assert r.decision == URGENT


def test_extraction_asks_claude_with_the_closed_schema():
    seen = []
    client = fake_claude('{"is_report": true, "symptoms": []}', seen)
    ex = ModelExtractor(Extractor({}, None), "https://api.anthropic.com", "claude-sonnet-5-5", 5, "k", client,
                        api="anthropic")  # fmt: skip
    raw = ex._ask("watoto 3 wana homa", Vocabulary(), date(2026, 12, 16))
    assert raw == {"is_report": True, "symptoms": []}
    fmt = json.loads(seen[0].content)["output_config"]["format"]
    assert fmt["schema"]["additionalProperties"] is False


def test_extraction_falls_back_to_rules_when_claude_fails():
    ex = ModelExtractor(Extractor({}, None), "https://api.anthropic.com", "claude-sonnet-5-5", 5, "k",
                        fake_claude(status=529, error_type="overloaded_error"), api="anthropic")  # fmt: skip
    r = ex.extract("watoto 3 wana homa", Vocabulary(), date(2026, 12, 16))
    assert any("model unavailable" in n for n in r.notes)
