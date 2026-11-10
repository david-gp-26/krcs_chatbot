"""Knowledge Base integration (docs/frappe_interface.md §2a) against a stand-in that follows the WebApp's
surveillance/knowledge_base.py: its response envelope, its access rules and its error codes."""

import json
import threading
import time
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
from fastapi.testclient import TestClient

from krcs_chatbot.api import create_app
from krcs_chatbot.config import Settings
from krcs_chatbot.knowledge_base import KnowledgeBaseClient, KnowledgeBaseHit, parse_thresholds, vocabulary_aliases
from krcs_chatbot.pipeline import ChatRequest, ResponseSupportPipeline
from krcs_chatbot.sources import KnowledgeBaseVocabularySource

from .conftest import CHP, TODAY

METHOD = "surveillance.knowledge_base.search"
PASSAGE = "surveillance.knowledge_base.get_passage"
VOCABULARY = "surveillance.knowledge_base.get_disease_vocabulary"
# The shape Frappe returns: a score at or above "high" is high, at or above "low" is medium.
THRESHOLDS = {"high": 0.60, "low": 0.45}
ROLES = {"CHP", "Nurse", "Facility Health Worker", "Surveillance Officer", "M&E Officer", "Public Health Specialist"}
REGIONS = {"Garissa", "Turkana", "Nairobi"}
VOCAB = [
    {"key": "awd-cholera", "name": "Acute Watery Diarrhoea / Cholera", "synonyms": ["kipindupindu"]},
    {"key": "measles", "name": "Measles", "synonyms": ["surua"]},
]


def passage(pid, text, score, **kw):
    return {
        "id": pid,
        "text": text,
        "score": score,
        "title": "IDSR Technical Guidelines",
        "doc": "KB-DOC-1",
        "version": "3rd ed. 2022",
        "category": "Guideline",
        "section": "Cholera",
        "page": 212,
        "chunk": 0,
        "diseases": ["awd-cholera"],
        "applied_to": ["All roles"],
        "regions": ["All regions"],
        "language": "English",
        "review_date": "2027-05-01",
        "expiry_date": None,
        "approval_status": "Approved",
        **kw,
    }


CHOLERA = passage("KBP-0001", "Collect a stool specimen before antibiotics.", 0.71)
WEAK = passage("KBP-0002", "Annex: cholera kit contents.", 0.50, section="Annex")
NURSE_ONLY = passage("KBP-0003", "Nurse-only rehydration protocol.", 0.80, applied_to=["Nurse"])
TURKANA_ONLY = passage("KBP-0004", "Turkana cholera treatment centres.", 0.75, regions=["Turkana"])
SW_CHOLERA = passage("KBP-0005", "Chukua sampuli ya kinyesi kabla ya dawa.", 0.68, language="Kiswahili")
EXPIRED = passage("KBP-0006", "Superseded 2019 guidance.", 0.90, expiry_date="2026-01-01")
DRAFT = passage("KBP-0007", "Draft guidance.", 0.95, approval_status="Draft")
SPECIALIST_ONLY = passage(
    "KBP-0008", "Specialist-only investigation notes.", 0.99, applied_to=["Public Health Specialist"]
)


class FakeFrappe:
    """Follows surveillance.knowledge_base: approved, unexpired passages for the requested audiences plus
    "All roles" and regions plus "All regions"; 417 for an empty query or an unknown audience/region; 404 for a
    passage not visible. Like the real app, a call WITHOUT `audience` is answered as the service account's own
    role (here Public Health Specialist), which is the leak the client must never trigger."""

    service_role = "Public Health Specialist"

    def __init__(
        self,
        passages=(),
        status=200,
        thresholds=THRESHOLDS,
        detected="awd-cholera",
        took_ms=41,
        delay=0.0,
        raise_exc=None,
    ):
        self.passages = list(passages)
        self.status = status
        self.thresholds = thresholds
        self.detected = detected
        self.took_ms = took_ms
        self.delay = delay
        self.raise_exc = raise_exc
        self.calls: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        if self.delay:
            time.sleep(self.delay)
        if self.raise_exc:
            raise self.raise_exc
        if self.status != 200:
            return self.error(self.status, "The knowledge base is temporarily unavailable.")
        p = request.url.params
        method = request.url.path.rsplit("/", 1)[-1]
        if method == VOCABULARY:
            return httpx.Response(200, json={"message": VOCAB})
        ctx = self.access(p.get("audience"), p.get("region"))
        if isinstance(ctx, httpx.Response):
            return ctx
        if method == PASSAGE:
            hit = next((x for x in self.passages if x["id"] == p["id"] and self.visible(x, ctx)), None)
            if hit is None:
                return self.error(404, "Passage not found or not available for this audience.")
            return httpx.Response(200, json={"message": self.out(hit) | {"score": None, "confidence": None}})
        if not p.get("query", "").strip():
            return self.error(417, "Query is empty.")
        boost = lambda x: 0.05 if p.get("language") and x["language"] == p["language"] else 0
        hits = sorted((x for x in self.passages if self.visible(x, ctx)), key=lambda x: -(x["score"] + boost(x)))
        detected = {"key": self.detected, "name": "Acute Watery Diarrhoea / Cholera"} if self.detected else None
        return httpx.Response(
            200,
            json={
                "message": {
                    "query": p["query"],
                    "count": len(hits),
                    "results": [self.out(h) for h in hits[: int(p.get("limit", 5))]],
                    "detected_disease": detected,
                    "score_range": [0, 1],
                    "confidence_thresholds": self.thresholds,
                    "took_ms": self.took_ms,
                }
            },
        )

    def access(self, audience, region):
        if audience:
            roles = [r.strip() for r in audience.split(",") if r.strip()]
            unknown = [r for r in roles if r not in ROLES and r != "All roles"]
            if unknown:
                return self.error(417, f"Unknown audience role(s): {', '.join(unknown)}")
        else:
            roles = [self.service_role]
        regions = None
        if region:
            regions = [r.strip() for r in region.split(",") if r.strip() and r.strip() != "All regions"]
            unknown = [r for r in regions if r not in REGIONS]
            if unknown:
                return self.error(417, f"Unknown region(s): {', '.join(unknown)}")
        return {"roles": roles, "regions": regions}

    @staticmethod
    def visible(x, ctx):
        if x["approval_status"] != "Approved":
            return False
        if not ({"All roles", *ctx["roles"]} & set(x["applied_to"])):
            return False
        if ctx["regions"] is not None and not ({"All regions", *ctx["regions"]} & set(x["regions"])):
            return False
        return not (x["expiry_date"] and x["expiry_date"] < TODAY.isoformat())

    def out(self, x):
        out = {k: v for k, v in x.items() if k != "applied_to"}
        # Frappe always bands with its own numeric settings, whatever it echoes in confidence_thresholds.
        t = self.thresholds if isinstance(self.thresholds.get("high"), float) else THRESHOLDS
        high, low = t.get("high", 0.6), t.get("low", 0.45)
        return out | {"confidence": "high" if x["score"] >= high else "medium" if x["score"] >= low else "low"}

    @staticmethod
    def error(status, message):
        # Frappe's error envelope: user-facing text in _server_messages, a traceback in exc (never surfaced).
        return httpx.Response(
            status,
            json={
                "exc_type": "ValidationError",
                "exc": "Traceback (most recent call last): secret internals",
                "_server_messages": json.dumps([json.dumps({"message": message})]),
            },
        )

    def client(self, **kwargs) -> KnowledgeBaseClient:
        kwargs.setdefault("clock", lambda: TODAY)
        return KnowledgeBaseClient(
            "http://frappe.test", "k", "s", transport=httpx.MockTransport(self), method=METHOD, **kwargs
        )


def test_one_call_with_all_roles_language_and_region():
    frappe = FakeFrappe([CHOLERA])
    found = frappe.client().search(
        "cholera specimen", ["CHP", "Nurse", "Guest"], limit=5, language="sw", region="Garissa"
    )
    (call,) = frappe.calls
    assert call.url.path == f"/api/method/{METHOD}"
    assert call.headers["Authorization"] == "token k:s"
    assert dict(call.url.params) == {
        "query": "cholera specimen",
        "limit": "5",
        "audience": "CHP,Nurse",
        "language": "Kiswahili",
        "region": "Garissa",
    }
    assert found.error is None and found.status == 200
    assert (found.detected_disease, found.detected_disease_name) == ("awd-cholera", "Acute Watery Diarrhoea / Cholera")
    assert found.confidence_thresholds == THRESHOLDS and found.thresholds_valid
    hit = found.hits[0]
    assert (hit.id, hit.key, hit.document, hit.language, hit.regions, hit.confidence) == (
        "KBP-0001",
        "KBP-0001",
        "KB-DOC-1",
        "en",
        ("All regions",),
        "high",
    )
    assert (hit.review_date, hit.expiry_date) == ("2027-05-01", "")
    assert hit.citation == "IDSR Technical Guidelines, Cholera, p. 212"


def test_multiple_regions_are_sent_in_one_parameter():
    frappe = FakeFrappe([CHOLERA, TURKANA_ONLY])
    found = frappe.client().search("cholera", CHP, region="Garissa,Turkana")
    assert frappe.calls[0].url.params["region"] == "Garissa,Turkana"
    assert {h.id for h in found.hits} == {"KBP-0001", "KBP-0004"}


def test_audiences_setting_drops_roles_the_knowledge_base_does_not_know():
    frappe = FakeFrappe([CHOLERA])
    frappe.client(audiences=["CHP", "Surveillance Officer"]).search("q", ["CHP", "System Manager"])
    assert frappe.calls[0].url.params["audience"] == "CHP"


@pytest.mark.parametrize("roles,audiences", [(["Guest"], ()), (["System Manager"], ("CHP",)), ([], ())])
def test_audience_is_never_omitted(roles, audiences):
    """Without `audience` Frappe searches as the service account's own role. With no qualifying role the client
    sends "All roles", so only documents open to everyone come back."""
    frappe = FakeFrappe([CHOLERA, SPECIALIST_ONLY])
    found = frappe.client(audiences=audiences).search("cholera", roles)
    assert frappe.calls[0].url.params["audience"] == "All roles"
    assert [h.id for h in found.returned] == ["KBP-0001"]


def test_only_high_confidence_is_shown_by_default():
    found = FakeFrappe([WEAK, CHOLERA]).client().search("q", CHP)
    assert [h.id for h in found.hits] == ["KBP-0001"]
    assert [h.id for h in found.returned] == ["KBP-0001", "KBP-0002"]


def test_medium_band_can_be_allowed():
    found = FakeFrappe([WEAK, CHOLERA]).client(min_confidence="medium").search("q", CHP)
    assert [h.id for h in found.hits] == ["KBP-0001", "KBP-0002"]


def test_frappe_band_is_used_even_when_thresholds_change():
    """Frappe recalibrated to high >= 0.80: the 0.71 passage is now medium, and the client follows Frappe."""
    found = FakeFrappe([CHOLERA], thresholds={"high": 0.80, "low": 0.30}).client().search("q", CHP)
    assert found.hits == [] and found.returned[0].confidence == "medium"
    assert found.confidence_thresholds == {"high": 0.80, "low": 0.30}


def test_band_comes_from_returned_thresholds_when_a_result_has_none():
    raw = {k: v for k, v in CHOLERA.items() if k != "confidence"}
    t = parse_thresholds({"high": 0.70, "low": 0.40})  # not the illustrative 0.60 / 0.45
    assert KnowledgeBaseHit.from_dict({**raw, "score": 0.70}, t).confidence == "high"  # boundary is inclusive
    assert KnowledgeBaseHit.from_dict({**raw, "score": 0.65}, t).confidence == "medium"
    assert KnowledgeBaseHit.from_dict({**raw, "score": 0.40}, t).confidence == "medium"
    assert KnowledgeBaseHit.from_dict({**raw, "score": 0.39}, t).confidence == "low"


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"high": 0.6},
        {"high": "0.6", "low": 0.4},
        {"high": 0.4, "low": 0.6},
        {"high": 1.5, "low": 0.4},
        {"high": True, "low": 0.4},
        [0.6, 0.45],
    ],
)
def test_missing_or_malformed_thresholds_are_never_replaced_by_constants(bad):
    assert parse_thresholds(bad) is None
    raw = {k: v for k, v in CHOLERA.items() if k != "confidence"}
    unknown = KnowledgeBaseHit.from_dict({**raw, "score": 0.99}, parse_thresholds(bad))
    assert unknown.confidence == "" and not unknown.meets("medium")


def test_malformed_thresholds_still_use_frappe_band():
    found = FakeFrappe([CHOLERA], thresholds={"high": "bad"}).client().search("q", CHP)
    assert not found.thresholds_valid and found.confidence_thresholds == {"high": "bad"}
    # The per-result band ("high" computed by Frappe with its own defaults) is still authoritative.
    assert [h.id for h in found.hits] == ["KBP-0001"]


def test_empty_results_are_not_an_error():
    found = FakeFrappe([], detected=None).client().search("cholera", CHP)
    assert found.error is None and found.hits == [] and found.returned == [] and found.detected_disease is None


@pytest.mark.parametrize(
    "status,kind,temporary",
    [
        (403, "forbidden", False),
        (417, "invalid_request", False),
        (404, "not_found", False),
        (503, "unavailable", True),
        (502, "unavailable", True),
        (500, "unavailable", True),
    ],
)
def test_errors_are_classified_and_returned_not_raised(status, kind, temporary):
    found = FakeFrappe(status=status).client().search("q", CHP)
    assert found.hits == [] and found.status == status and found.error_kind == kind and found.temporary is temporary
    # Frappe's message is kept for the log; its traceback is not.
    assert "temporarily unavailable" in found.error and "Traceback" not in found.error


def test_unknown_audience_or_region_and_empty_query_are_417():
    assert FakeFrappe([CHOLERA]).client().search("q", CHP, region="Atlantis").error_kind == "invalid_request"
    assert FakeFrappe([CHOLERA]).client(audiences=()).search("q", ["Martian"]).error_kind == "invalid_request"
    assert FakeFrappe([CHOLERA]).client().search("  ", CHP).error_kind == "invalid_request"


def test_timeout_and_connection_errors():
    timeout = FakeFrappe(raise_exc=httpx.ReadTimeout("read timed out")).client().search("q", CHP)
    assert timeout.error_kind == "timeout" and timeout.temporary and timeout.hits == []
    down = FakeFrappe(raise_exc=httpx.ConnectError("refused")).client().search("q", CHP)
    assert down.error_kind == "unavailable" and down.temporary


def test_malformed_body_is_an_error_not_an_empty_result():
    class NotJson(FakeFrappe):
        def __call__(self, request):
            return httpx.Response(200, text="<html>proxy error</html>")

    found = NotJson().client().search("q", CHP)
    assert found.error_kind == "malformed" and found.hits == []


def test_took_ms_and_elapsed_time_are_recorded_separately(caplog):
    caplog.set_level("INFO", logger="krcs_chatbot")
    found = FakeFrappe([CHOLERA], took_ms=41, delay=0.05).client().search("q", CHP)
    assert found.took_ms == 41 and found.elapsed_ms >= 50
    assert "took_ms=41" in caplog.text and "returned=1 shown=1" in caplog.text
    assert "q" not in caplog.text.split("knowledge_base search ok")[1].split("took_ms")[0]  # no query text


def test_slow_first_request_inside_the_timeout_succeeds():
    found = FakeFrappe([CHOLERA], took_ms=2400, delay=0.3).client(timeout=10.0).search("q", CHP)
    assert found.error is None and found.took_ms == 2400 and [h.id for h in found.hits] == ["KBP-0001"]


def test_timeout_is_enforced_against_a_real_slow_server():
    """A server that answers after 3 s; the client gives up at its timeout instead of hanging."""

    class Slow(BaseHTTPRequestHandler):
        def do_GET(self):
            time.sleep(3)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = KnowledgeBaseClient(f"http://127.0.0.1:{server.server_port}", "k", "s", timeout=0.5)
        start = time.perf_counter()
        found = client.search("q", CHP)
        assert found.error_kind == "timeout" and time.perf_counter() - start < 2.5
    finally:
        server.shutdown()


def test_expired_passages_are_never_shown_even_if_returned():
    """Frappe filters expiry itself; if a stale index still returned one, the client drops it."""

    class Stale(FakeFrappe):
        visible = staticmethod(lambda x, ctx: True)

    found = Stale([EXPIRED, CHOLERA]).client().search("q", CHP)
    assert [h.id for h in found.hits] == ["KBP-0001"]


def test_access_rules_are_frappes_and_nothing_leaks():
    frappe = FakeFrappe([CHOLERA, NURSE_ONLY, TURKANA_ONLY, EXPIRED, DRAFT, SPECIALIST_ONLY])
    chp_garissa = frappe.client().search("cholera", CHP, region="Garissa")
    assert {h.id for h in chp_garissa.returned} == {"KBP-0001"}
    nurse_turkana = frappe.client().search("cholera", ["CHP", "Nurse"], region="Turkana")
    assert {h.id for h in nurse_turkana.returned} == {"KBP-0001", "KBP-0003", "KBP-0004"}


def test_kiswahili_passages_are_ranked_first_and_labelled():
    found = FakeFrappe([CHOLERA, SW_CHOLERA]).client().search("kipindupindu sampuli", CHP, language="sw")
    assert [(h.id, h.language) for h in found.hits] == [("KBP-0005", "sw"), ("KBP-0001", "en")]
    assert found.detected_disease == "awd-cholera"


@pytest.mark.parametrize("raw", [{"title": "T", "version": "1"}, {"text": "text only"}])
def test_results_without_text_or_title_are_dropped(raw):
    assert KnowledgeBaseHit.from_dict(raw) is None


def test_page_section_is_not_repeated_in_citation():
    hit = KnowledgeBaseHit.from_dict({"title": "SOP", "section": "Page 4", "page": 4, "text": "x"})
    assert hit.citation == "SOP, Page 4"


def test_min_confidence_must_be_high_or_medium():
    with pytest.raises(ValueError):
        FakeFrappe().client(min_confidence="low")


def test_passage_is_fetched_by_id_with_the_same_audience_and_region():
    frappe = FakeFrappe([CHOLERA])
    found = frappe.client().get_passage("KBP-0001", ["CHP", "Nurse"], region="Garissa")
    (call,) = frappe.calls
    assert call.url.path == f"/api/method/{PASSAGE}"
    assert dict(call.url.params) == {"id": "KBP-0001", "audience": "CHP,Nurse", "region": "Garissa"}
    assert [h.id for h in found.hits] == ["KBP-0001"] and found.hits[0].text == CHOLERA["text"]


@pytest.mark.parametrize(
    "pid,roles,region",
    [
        ("KBP-0003", CHP, None),  # another audience's passage
        ("KBP-0004", CHP, "Garissa"),  # another region's passage
        ("KBP-0008", ["Guest"], None),  # service account's audience must not leak to the public
        ("KBP-0006", CHP, None),  # expired
        ("KBP-0007", CHP, None),  # draft
        ("KBP-9999", CHP, None),  # re-indexed or deleted
    ],
)
def test_passage_not_visible_is_404_and_not_shown(pid, roles, region):
    frappe = FakeFrappe([CHOLERA, NURSE_ONLY, TURKANA_ONLY, EXPIRED, DRAFT, SPECIALIST_ONLY])
    found = frappe.client().get_passage(pid, roles, region=region)
    assert found.hits == [] and found.error_kind == "not_found" and found.status == 404


def test_passage_forbidden_is_not_retried_with_broader_access():
    frappe = FakeFrappe(status=403)
    found = frappe.client().get_passage("KBP-0001", CHP)
    assert found.error_kind == "forbidden" and len(frappe.calls) == 1


def test_passage_returned_but_expired_is_not_shown():
    class Stale(FakeFrappe):
        visible = staticmethod(lambda x, ctx: True)

    found = Stale([EXPIRED]).client().get_passage("KBP-0006", CHP)
    assert found.hits == [] and found.error_kind == "not_found"


def test_vocabulary_becomes_the_disease_aliases():
    diseases = vocabulary_aliases(VOCAB)
    assert diseases["awd-cholera"] == {
        "label": "Acute Watery Diarrhoea / Cholera",
        "aliases": [
            "awd-cholera",
            "Acute Watery Diarrhoea / Cholera",
            "Acute Watery Diarrhoea",
            "Cholera",
            "kipindupindu",
        ],
    }
    assert vocabulary_aliases([{"name": "no key"}, *VOCAB]).keys() == {"awd-cholera", "measles"}
    with pytest.raises(ValueError):
        vocabulary_aliases({"not": "a list"})


def test_knowledge_base_source_has_no_protocols_and_frappes_vocabulary(settings):
    frappe = FakeFrappe()
    source = KnowledgeBaseVocabularySource(
        "http://frappe.test",
        "k",
        "s",
        stage_keywords_path=settings.aliases_path,
        transport=httpx.MockTransport(frappe),
    )
    bundle = source.load()
    assert frappe.calls[0].url.path == f"/api/method/{VOCABULARY}"
    assert bundle.records == [] and set(bundle.aliases.disease_aliases) == {"awd-cholera", "measles"}
    assert bundle.aliases.analyse("dalili za kipindupindu").diseases == ["awd-cholera"]
    assert bundle.aliases.stage_keywords  # stage phrases still come from the local file


@pytest.fixture
def kb_pipeline(records, aliases, settings):
    def build(frappe: FakeFrappe, **overrides) -> ResponseSupportPipeline:
        s = Settings(**{**settings.__dict__, **overrides})
        return ResponseSupportPipeline.from_records(
            records, aliases, s, clock=lambda: TODAY, knowledge_base=frappe.client()
        )

    return build


@pytest.fixture
def kb_only(settings):
    """Frappe's Knowledge Base alone: no protocols, Frappe's vocabulary."""

    def build(frappe: FakeFrappe, **overrides) -> ResponseSupportPipeline:
        s = Settings(**{**settings.__dict__, **overrides})
        source = KnowledgeBaseVocabularySource(
            "http://frappe.test",
            "k",
            "s",
            stage_keywords_path=s.aliases_path,
            transport=httpx.MockTransport(frappe),
        )
        p = ResponseSupportPipeline(s, clock=lambda: TODAY, source=source, knowledge_base=frappe.client())
        p.reload()
        frappe.calls.clear()
        return p

    return build


# A role that no protocol is written for, so the Knowledge Base is asked.
NO_PROTOCOL = "cholera symptoms"
NO_PROTOCOL_ROLE = "M&E Officer"


def test_no_protocol_match_falls_back_to_knowledge_base_verbatim(kb_pipeline):
    frappe = FakeFrappe([CHOLERA])
    r = kb_pipeline(frappe).chat(ChatRequest(NO_PROTOCOL, [NO_PROTOCOL_ROLE], language="en", location="Garissa"))
    assert (r.outcome, r.reason) == ("reference", "knowledge_base")
    assert CHOLERA["text"] in r.message
    assert "Source: IDSR Technical Guidelines, Cholera, p. 212" in r.message
    assert "Document version: 3rd ed. 2022" in r.message
    params = frappe.calls[0].url.params
    assert (params["region"], params["language"], params["audience"]) == ("Garissa", "English", NO_PROTOCOL_ROLE)
    assert "disease" not in params


def test_several_passages_show_the_best_and_list_all(kb_pipeline):
    r = kb_pipeline(FakeFrappe([CHOLERA, TURKANA_ONLY])).chat(
        ChatRequest(NO_PROTOCOL, [NO_PROTOCOL_ROLE], language="en", location="Turkana")
    )
    assert r.outcome == "reference" and TURKANA_ONLY["text"] in r.message and CHOLERA["text"] not in r.message
    assert [d.id for d in r.documents] == ["KBP-0004", "KBP-0001"]


def test_english_passage_for_kiswahili_user_carries_the_fallback_note(kb_pipeline):
    r = kb_pipeline(FakeFrappe([CHOLERA])).chat(ChatRequest(NO_PROTOCOL, [NO_PROTOCOL_ROLE], language="sw"))
    assert r.outcome == "reference" and r.message.startswith("(Mwongozo huu unapatikana kwa Kiingereza pekee")


def test_kiswahili_passage_for_kiswahili_user_has_no_fallback_note(kb_pipeline):
    r = kb_pipeline(FakeFrappe([CHOLERA, SW_CHOLERA])).chat(
        ChatRequest("dalili za kipindupindu", [NO_PROTOCOL_ROLE], language="sw")
    )
    assert r.outcome == "reference" and r.message.startswith("Sikupata mwongozo") and SW_CHOLERA["text"] in r.message


def test_weak_passages_escalate(kb_pipeline):
    r = kb_pipeline(FakeFrappe([WEAK])).chat(ChatRequest(NO_PROTOCOL, [NO_PROTOCOL_ROLE], language="en"))
    assert (r.outcome, r.reason) == ("escalate", "no_match")
    assert [h.id for h in r.knowledge_base.returned] == ["KBP-0002"]


def test_public_users_are_not_given_passages_unless_allowed(kb_pipeline):
    frappe = FakeFrappe([CHOLERA, SPECIALIST_ONLY])
    r = kb_pipeline(frappe).chat(ChatRequest(NO_PROTOCOL, ["Guest"], language="en"))
    assert r.outcome == "escalate" and frappe.calls == []
    r = kb_pipeline(frappe, knowledge_base_public=True).chat(ChatRequest(NO_PROTOCOL, ["Guest"], language="en"))
    assert r.outcome == "reference" and frappe.calls[0].url.params["audience"] == "All roles"
    assert [d.id for d in r.documents] == ["KBP-0001"]  # never the service account's audience


def test_protocol_answers_do_not_call_knowledge_base(kb_pipeline):
    frappe = FakeFrappe([CHOLERA])
    r = kb_pipeline(frappe).chat(ChatRequest("What should I do if I suspect cholera?", CHP, language="en"))
    assert r.outcome == "answer" and frappe.calls == []


def test_diseases_the_corpus_marks_unsupported_escalate_without_asking(kb_pipeline):
    frappe = FakeFrappe([CHOLERA])
    r = kb_pipeline(frappe).chat(ChatRequest("mpox symptoms", [NO_PROTOCOL_ROLE], language="en"))
    assert r.outcome == "escalate" and frappe.calls == []


def test_off_topic_questions_are_searched_but_not_answered(kb_pipeline):
    """Frappe detects no disease and the question names no disease or step: even a high score is not shown."""
    frappe = FakeFrappe([CHOLERA], detected=None)
    r = kb_pipeline(frappe).chat(ChatRequest("what is the weather in Nairobi", [NO_PROTOCOL_ROLE], language="en"))
    assert r.outcome == "escalate" and len(frappe.calls) == 1 and CHOLERA["text"] not in r.message


def test_frappes_disease_detection_is_enough_to_answer(kb_only):
    """ "kipindupindu" alone: Frappe detects awd-cholera from its own synonyms."""
    frappe = FakeFrappe([CHOLERA])
    r = kb_only(frappe).chat(ChatRequest("kipindupindu", [NO_PROTOCOL_ROLE], language="sw"))
    assert r.outcome == "reference" and r.knowledge_base.detected_disease == "awd-cholera"


@pytest.mark.parametrize(
    "frappe,kind",
    [(FakeFrappe(), None), (FakeFrappe(status=503), "unavailable"), (FakeFrappe(status=417), "invalid_request")],
)
def test_empty_or_failed_search_escalates(kb_pipeline, frappe, kind):
    r = kb_pipeline(frappe).chat(ChatRequest(NO_PROTOCOL, [NO_PROTOCOL_ROLE], language="en"))
    assert (r.outcome, r.reason) == ("escalate", "no_match")
    assert r.knowledge_base.error_kind == kind and (r.knowledge_base_error is not None) == (kind is not None)


@pytest.mark.parametrize("frappe", [FakeFrappe(status=503), FakeFrappe(raise_exc=httpx.ReadTimeout("slow"))])
def test_outage_says_temporarily_unavailable_and_escalates(kb_pipeline, frappe):
    r = kb_pipeline(frappe).chat(ChatRequest(NO_PROTOCOL, [NO_PROTOCOL_ROLE], language="en"))
    assert r.outcome == "escalate" and "temporarily unavailable" in r.message and "has been passed to" in r.message
    assert len(frappe.calls) == 1  # no automatic retry


def test_no_match_message_is_not_the_outage_message(kb_pipeline):
    r = kb_pipeline(FakeFrappe([])).chat(ChatRequest(NO_PROTOCOL, [NO_PROTOCOL_ROLE], language="en"))
    assert "could not find approved guidance" in r.message and "temporarily" not in r.message


def test_selected_passage_is_fetched_again(kb_pipeline):
    frappe = FakeFrappe([CHOLERA])
    r = kb_pipeline(frappe).chat(
        ChatRequest("", [NO_PROTOCOL_ROLE], language="en", location="Garissa", selected_passage_id="KBP-0001")
    )
    assert (r.outcome, r.reason) == ("reference", "user_selected") and CHOLERA["text"] in r.message
    assert frappe.calls[0].url.path == f"/api/method/{PASSAGE}"
    assert frappe.calls[0].url.params["region"] == "Garissa"


@pytest.mark.parametrize(
    "pid,roles", [("KBP-0003", [NO_PROTOCOL_ROLE]), ("KBP-0006", [NO_PROTOCOL_ROLE]), ("KBP-0001", ["Guest"])]
)
def test_selected_passage_not_available_escalates_without_its_text(kb_pipeline, pid, roles):
    frappe = FakeFrappe([CHOLERA, NURSE_ONLY, EXPIRED])
    r = kb_pipeline(frappe).chat(ChatRequest("", roles, language="en", selected_passage_id=pid))
    assert (r.outcome, r.reason) == ("escalate", "selection_not_available")
    assert all(p["text"] not in r.message for p in (CHOLERA, NURSE_ONLY, EXPIRED))


def test_kb_only_mode_answers_from_the_knowledge_base(kb_only):
    p = kb_only(FakeFrappe([CHOLERA]))
    assert p.index.records == [] and sorted(p.index.aliases.disease_aliases) == ["awd-cholera", "measles"]
    r = p.chat(ChatRequest("what should I do about cholera", [NO_PROTOCOL_ROLE], language="en"))
    assert r.outcome == "reference" and CHOLERA["text"] in r.message


def test_kb_only_mode_keeps_report_counts_and_services(kb_only):
    p = kb_only(FakeFrappe([CHOLERA]))
    r = p.chat(
        ChatRequest(
            "How many cholera reports this week?",
            ["Surveillance Officer"],
            language="en",
            capabilities=["view_reports"],
        )
    )
    assert r.outcome == "count" and r.report_query.filters["suspected_disease"] == ["awd-cholera"]
    assert p.chat(ChatRequest("What services are there?", CHP, language="en")).outcome == "info"


def test_chat_api_returns_documents_and_trace(kb_pipeline):
    s = Settings(refresh_seconds=0)
    with TestClient(create_app(kb_pipeline(FakeFrappe([WEAK, CHOLERA])), s)) as c:
        r = c.post("/chat", json={"message": NO_PROTOCOL, "roles": [NO_PROTOCOL_ROLE], "language": "en"}).json()
    assert r["outcome"] == "reference" and r["escalate"] is False and r["protocol"] is None
    assert r["documents"] == [
        {
            "id": "KBP-0001",
            "doc": "KB-DOC-1",
            "title": "IDSR Technical Guidelines",
            "version": "3rd ed. 2022",
            "section": "Cholera",
            "page": 212,
            "citation": "IDSR Technical Guidelines, Cholera, p. 212",
            "category": "Guideline",
            "diseases": ["awd-cholera"],
            "regions": ["All regions"],
            "language": "en",
            "score": 0.71,
            "confidence": "high",
            "review_date": "2027-05-01",
            "expiry_date": None,
        }
    ]
    kb = r["trace"]["knowledge_base"]
    assert kb.pop("elapsed_ms") >= 0
    assert kb == {
        "detected_disease": "awd-cholera",
        "detected_disease_name": "Acute Watery Diarrhoea / Cholera",
        "confidence_thresholds": THRESHOLDS,
        "thresholds_valid": True,
        "results": [
            {"id": "KBP-0001", "score": 0.71, "confidence": "high"},
            {"id": "KBP-0002", "score": 0.5, "confidence": "medium"},
        ],
        "took_ms": 41,
        "status": 200,
        "error_kind": None,
    }


def test_chat_api_traces_failures_and_accepts_a_selected_passage(kb_pipeline):
    s = Settings(refresh_seconds=0)
    with TestClient(create_app(kb_pipeline(FakeFrappe(status=503)), s)) as c:
        r = c.post("/chat", json={"message": NO_PROTOCOL, "roles": [NO_PROTOCOL_ROLE], "language": "en"}).json()
    assert r["escalate"] and r["trace"]["knowledge_base"]["error_kind"] == "unavailable"
    assert r["trace"]["knowledge_base_error"].startswith("HTTP 503")
    with TestClient(create_app(kb_pipeline(FakeFrappe([CHOLERA])), s)) as c:
        r = c.post(
            "/chat", json={"message": "1", "roles": [NO_PROTOCOL_ROLE], "selected_passage_id": "KBP-0001"}
        ).json()
    assert r["outcome"] == "reference" and r["documents"][0]["id"] == "KBP-0001"


def test_today_fixture_is_before_passage_dates():
    assert date(2027, 5, 1) > TODAY and TODAY.isoformat() > EXPIRED["expiry_date"]
