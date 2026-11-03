"""The corpus contract in docs/frappe_interface.md §2, plus the demo's stand-in Frappe helpers
(demo/frappe_side)."""

import json

import httpx
import pytest

from frappe_side import core, lifecycle
from frappe_side.payload import (
    alias_file_to_terms,
    build_corpus_payload,
    protocol_docname,
    service_record_to_doc,
    terms_to_aliases,
)
from krcs_chatbot.config import DATA_DIR
from krcs_chatbot.sources import FrappeCorpusSource


@pytest.fixture(scope="module")
def sample():
    corpus = json.loads((DATA_DIR / "response_protocol_reference.json").read_text(encoding="utf-8"))
    aliases = json.loads((DATA_DIR / "disease_aliases.json").read_text(encoding="utf-8"))
    return corpus, aliases


def frappe_payload(corpus, aliases, only_active=True):
    """What get_retrieval_corpus returns, built from Frappe-shaped documents."""
    docs = [service_record_to_doc(r) for r in corpus["protocols"]]
    if only_active:
        docs = [d for d in docs if d["status"] == "Active"]
    audience = [{"parent": d["name"], "role": r["role"]} for d in docs for r in d["audience"]]
    regions = [{"parent": d["name"], "region": r["region"]} for d in docs for r in d["regions"]]
    return build_corpus_payload(docs, audience, regions, alias_file_to_terms(aliases), {"escalation_contact": "desk"})


def test_payload_round_trip_preserves_records(sample):
    corpus, aliases = sample
    payload = frappe_payload(corpus, aliases, only_active=False)
    original = sorted(
        corpus["protocols"], key=lambda r: protocol_docname(r["protocol_id"], r["language"], r["source_version"])
    )
    for before, after in zip(original, payload["protocols"], strict=True):
        for key in (
            "protocol_id",
            "language",
            "status",
            "action_stage",
            "approved_content",
            "effective_date",
            "review_date",
        ):
            assert before[key] == after[key], key
        assert sorted(before["audience"]) == after["audience"]
        assert after["placeholder"] is before["placeholder"]
        assert after["icd11"] == before.get("icd11", [])


def test_terms_round_trip(sample):
    _, aliases = sample
    rebuilt = terms_to_aliases(alias_file_to_terms(aliases))
    assert rebuilt["diseases"]["awd-cholera"]["aliases"] == aliases["diseases"]["awd-cholera"]["aliases"]
    assert rebuilt["stage_keywords"]["immediate_action"] == aliases["stage_keywords"]["immediate_action"]
    assert rebuilt["unsupported_diseases"]["mpox"] == aliases["unsupported_diseases"]["mpox"]


def test_frappe_source_parses_corpus_endpoint(sample):
    corpus, aliases = sample
    payload = frappe_payload(corpus, aliases)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/method/surveillance.chatbot.api.get_retrieval_corpus"
        assert request.headers["Authorization"] == "token k:s"
        return httpx.Response(200, json={"message": payload})

    bundle = FrappeCorpusSource("http://frappe.test", "k", "s", transport=httpx.MockTransport(handler)).load()
    assert len(bundle.records) == sum(1 for r in corpus["protocols"] if r["status"] == "active")
    assert all(r.status == "active" for r in bundle.records)
    assert bundle.overrides == {"escalation_contact": "desk"}
    assert "kipindupindu" in bundle.aliases.disease_aliases["awd-cholera"]


def test_corpus_method_is_configurable(sample):
    payload = frappe_payload(*sample)
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(200, json={"message": payload})

    FrappeCorpusSource(
        "http://frappe.test", "k", "s", transport=httpx.MockTransport(handler), method="surveillance.api.chatbot_corpus"
    ).load()
    assert seen == ["/api/method/surveillance.api.chatbot_corpus"]


def test_regions_map_to_location_applicability(sample):
    corpus, _ = sample
    record = dict(corpus["protocols"][0], location_applicability=["Turkana"])
    doc = service_record_to_doc(record)
    assert doc["regions"] == [{"region": "Turkana"}]
    payload = build_corpus_payload([doc], [], [{"parent": doc["name"], "region": "Turkana"}], [], {})
    assert payload["protocols"][0]["location_applicability"] == ["Turkana"]


@pytest.mark.parametrize(
    "old, new",
    [
        (None, "Draft"),
        ("Draft", "Public Health Review"),
        ("Public Health Review", "Approved"),
        ("Approved", "Active"),
        ("Active", "Superseded"),
        ("Active", "Expired"),
        ("Public Health Review", "Draft"),
    ],
)
def test_allowed_transitions(old, new):
    lifecycle.check_transition(old, new, is_approver=True)


@pytest.mark.parametrize(
    "old, new", [(None, "Active"), ("Draft", "Approved"), ("Draft", "Active"), ("Expired", "Active")]
)
def test_blocked_transitions(old, new):
    with pytest.raises(lifecycle.LifecycleError):
        lifecycle.check_transition(old, new, is_approver=True)


def test_only_approvers_approve_or_activate():
    with pytest.raises(lifecycle.ApproverRequired):
        lifecycle.check_transition("Public Health Review", "Approved", is_approver=False)
    with pytest.raises(lifecycle.ApproverRequired):
        lifecycle.check_transition("Approved", "Active", is_approver=False)
    lifecycle.check_transition("Draft", "Public Health Review", is_approver=False)
    lifecycle.check_transition("Active", "Expired", is_approver=False)  # scheduler / supersede


def test_locked_content_detects_edits():
    before = {"approved_content": "A", "audience": [{"role": "CHP"}], "effective_date": "2026-04-01"}
    same = {"approved_content": "A", "audience": [{"role": "CHP"}], "effective_date": "2026-04-01"}
    edited = {
        "approved_content": "B",
        "audience": [{"role": "CHP"}, {"role": "Surveillance Officer"}],
        "effective_date": "2026-04-01",
    }
    assert lifecycle.changed_locked_fields("Active", before, same) == []
    assert lifecycle.changed_locked_fields("Active", before, edited) == ["approved_content", "audience"]
    assert lifecycle.changed_locked_fields("Draft", before, edited) == []


def ctx(**kw):
    return core.UserContext(**({"user": "amina@x", "roles": ["CHP"], "language": "sw", "region": "Garissa"} | kw))


def test_build_chat_request():
    r = core.build_chat_request(ctx(), "  cholera  ")
    assert r["message"] == "cholera" and r["roles"] == ["CHP"] and r["language"] == "sw" and r["location"] == "Garissa"
    assert core.build_chat_request(ctx(), "x", language="en-GB")["language"] == "en"
    assert core.build_chat_request(ctx(roles=[]), "x")["roles"] == ["Guest"]


def test_clean_roles_and_language():
    assert core.clean_roles(["All", "Guest", "CHP", "CHP", "Desk User"]) == ["CHP"]
    assert core.user_language("sw") == "sw" and core.user_language("fr") is None and core.user_language(None) is None


def test_fallback_is_fixed_template():
    r = core.fallback_response({"request_id": "r1", "language": "sw"}, "the desk")
    assert r["outcome"] == "escalate" and r["reason"] == "service_unavailable"
    assert r["message"] == core.SERVICE_UNAVAILABLE["sw"].format(contact="the desk")


def test_log_and_escalation_fields():
    response = {
        "request_id": "r1",
        "route": "protocol_query",
        "outcome": "escalate",
        "reason": "no_match",
        "language": "en",
        "message": "…",
        "protocol": None,
        "options": [],
        "confidence": 0.1,
        "latency_ms": 3.2,
        "trace": {"corpus_version": "abc"},
    }
    log = core.query_log_fields(ctx(), "WhatsApp", "q?", response, None)
    assert log["corpus_version"] == "abc" and log["protocol"] is None and log["user_roles"] == "CHP"
    esc = core.escalation_fields(ctx(), "WhatsApp", "q?", response, "CQL-1")
    assert esc["status"] == "Open" and esc["query_log"] == "CQL-1" and esc["region"] == "Garissa"
    assert core.escalation_fields(ctx(), "WhatsApp", "q?", response | {"outcome": "answer"}, "CQL-1") is None


def test_protocol_link_matches_docname():
    response = {
        "request_id": "r",
        "outcome": "answer",
        "protocol": {
            "protocol_id": "cholera_referral",
            "language": "en",
            "source_version": "2026-04",
            "title": "t",
            "citation": "c",
            "placeholder": False,
        },
    }
    assert core.query_log_fields(ctx(), "Mobile", "q", response, None)["protocol"] == "cholera_referral-en-2026-04"
    pub = core.public_response(response, "CQL-9")
    assert pub["protocol"]["version"] == "2026-04" and "trace" not in pub and "confidence" not in pub


@pytest.mark.parametrize(
    "value, expected", [(True, "Yes"), ("1", "Yes"), ("true", "Yes"), (False, "No"), ("0", "No"), (None, ""), ("", "")]
)
def test_parse_helpful(value, expected):
    assert core.parse_helpful(value) == expected
