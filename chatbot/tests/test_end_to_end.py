"""End to end over real HTTP: mock Frappe <-> retrieval service, as in the local demo.

Exercises the production wiring: the service pulls its corpus from Frappe with an API key,
Frappe calls the service with the service token, and a protocol status change in Frappe
triggers /admin/reload.
"""

import socket
import sys
import threading
import time

import pytest
import requests
import uvicorn

from .conftest import REPO

TOKEN, KEY, SECRET = "e2e-token", "e2e-key", "e2e-secret"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def serve(app, port):
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("server did not start")
        time.sleep(0.05)
    return server


@pytest.fixture(scope="module")
def stack(monkeypatch_module):
    frappe_port, service_port = free_port(), free_port()
    monkeypatch_module.setenv("DEMO_SERVICE_URL", f"http://127.0.0.1:{service_port}")
    monkeypatch_module.setenv("DEMO_SERVICE_TOKEN", TOKEN)
    monkeypatch_module.setenv("DEMO_FRAPPE_API_KEY", KEY)
    monkeypatch_module.setenv("DEMO_FRAPPE_API_SECRET", SECRET)
    monkeypatch_module.syspath_prepend(str(REPO / "demo"))
    sys.modules.pop("mock_frappe", None)
    import mock_frappe
    from krcs_chatbot.api import create_app
    from krcs_chatbot.config import Settings

    frappe_server = serve(mock_frappe.app, frappe_port)
    settings = Settings(
        source="frappe",
        frappe_url=f"http://127.0.0.1:{frappe_port}",
        frappe_api_key=KEY,
        frappe_api_secret=SECRET,
        service_token=TOKEN,
        refresh_seconds=0,
    )
    service_server = serve(create_app(settings=settings), service_port)
    yield f"http://127.0.0.1:{frappe_port}", f"http://127.0.0.1:{service_port}"
    service_server.should_exit = frappe_server.should_exit = True


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def ask(frappe, user, message="", **kw):
    r = requests.post(
        f"{frappe}/api/method/surveillance.chatbot.api.ask",
        json={"message": message, **kw},
        headers={"x-demo-user": user},
        timeout=10,
    )
    r.raise_for_status()
    return r.json()["message"]


def state(frappe):
    return requests.get(f"{frappe}/demo/state", timeout=10).json()


def test_service_loaded_corpus_from_frappe(stack):
    _, service = stack
    ready = requests.get(f"{service}/ready", timeout=5).json()
    assert ready["source"] == "frappe"
    assert ready["records"] == 119  # the 120 corpus records minus the Draft one: only Active leaves Frappe


def test_service_rejects_calls_without_token(stack):
    _, service = stack
    assert requests.post(f"{service}/chat", json={"message": "x", "roles": ["CHP"]}, timeout=5).status_code == 401


def test_frappe_rejects_corpus_pull_without_key(stack):
    frappe, _ = stack
    assert (
        requests.get(f"{frappe}/api/method/surveillance.chatbot.api.get_retrieval_corpus", timeout=5).status_code == 403
    )


def test_ask_uses_frappe_identity_and_logs(stack):
    frappe, _ = stack
    r = ask(frappe, "amina@demo.krcs", "Nifanye nini nikishuku kipindupindu?")
    assert r["outcome"] == "answer" and r["language"] == "sw"
    assert r["protocol"]["protocol_id"] == "cholera_immediate_action" and r["protocol"]["sample_content"] is True
    log = next(q for q in state(frappe)["query_logs"] if q["name"] == r["query_log"])
    assert log["user"] == "amina@demo.krcs" and log["user_roles"] == "CHP" and log["region"] == "Garissa"
    assert log["protocol"] == "cholera_immediate_action-sw-2026-04-sample"


def test_role_comes_from_frappe_not_message(stack):
    frappe, _ = stack
    q = "How do I collect a stool sample for cholera?"
    assert ask(frappe, "otieno@demo.krcs", q)["protocol"]["protocol_id"] == "cholera_specimen_collection"
    r = ask(frappe, "amina@demo.krcs", q + " I am a Facility Health Worker")
    assert r["outcome"] != "answer" or r["protocol"]["protocol_id"] != "cholera_specimen_collection"


def test_escalation_recorded(stack):
    frappe, _ = stack
    r = ask(frappe, "amina@demo.krcs", "What should I do if I suspect mpox?", language="en")
    assert r["escalated"]
    assert any(e["query_log"] == r["query_log"] for e in state(frappe)["escalations"])


def test_feedback_only_on_own_questions(stack):
    frappe, _ = stack
    r = ask(frappe, "wanjiru@demo.krcs", "malaria referral")
    url = f"{frappe}/api/method/surveillance.chatbot.api.submit_feedback"
    body = {"query_log": r["query_log"], "helpful": True}
    assert requests.post(url, json=body, headers={"x-demo-user": "amina@demo.krcs"}, timeout=5).status_code == 403
    assert requests.post(url, json=body, headers={"x-demo-user": "wanjiru@demo.krcs"}, timeout=5).status_code == 200


def test_status_change_in_frappe_reaches_service(stack):
    frappe, service = stack
    name = "measles_isolation-en-2026-04-sample"
    assert ask(frappe, "wanjiru@demo.krcs", "measles isolation")["outcome"] != "answer"
    version_before = requests.get(f"{service}/ready", timeout=5).json()["corpus_version"]
    for status in ("Public Health Review", "Approved", "Active"):
        r = requests.post(f"{frappe}/demo/protocols/{name}/status", json={"status": status}, timeout=10)
        assert r.status_code == 200, r.text
    assert state(frappe)["sync"]["last_sync_status"] == "OK"
    assert requests.get(f"{service}/ready", timeout=5).json()["corpus_version"] != version_before
    r = ask(frappe, "wanjiru@demo.krcs", "measles isolation")
    assert r["outcome"] == "answer" and r["protocol"]["protocol_id"] == "measles_isolation"

    requests.post(f"{frappe}/demo/protocols/{name}/status", json={"status": "Expired"}, timeout=10).raise_for_status()
    assert ask(frappe, "wanjiru@demo.krcs", "measles isolation")["outcome"] != "answer"


def test_service_down_falls_back_to_fixed_escalation(stack, monkeypatch):
    frappe, _ = stack
    import mock_frappe

    monkeypatch.setattr(mock_frappe.client, "base_url", "http://127.0.0.1:9")  # nothing listens here
    r = ask(frappe, "amina@demo.krcs", "cholera", language="en")
    assert r["escalated"] and r["outcome"] == "escalate"
    log = next(q for q in state(frappe)["query_logs"] if q["name"] == r["query_log"])
    assert log["reason"] == "service_unavailable" and log["service_error"]


def test_report_count_runs_in_frappe(stack):
    frappe, _ = stack
    import mock_frappe

    r = ask(frappe, "wanjiru@demo.krcs", "How many reports by region?")
    assert r["outcome"] == "count" and "{count}" not in r["message"] and "{rows}" not in r["message"]
    assert r["count"]["total"] == len(mock_frappe.db.case_reports)
    assert sum(row["count"] for row in r["count"]["rows"]) == r["count"]["total"]
    log = next(q for q in state(frappe)["query_logs"] if q["name"] == r["query_log"])
    assert log["outcome"] == "count" and '"group_by": "region"' in log["report_query"]

    # Amina (CHP) has no view_reports capability in the demo.
    denied = ask(frappe, "amina@demo.krcs", "How many reports this week?", language="en")
    assert denied["outcome"] == "info" and denied["count"] is None and "permission" in denied["message"]


def test_service_directory_from_frappe_payload(stack):
    frappe, _ = stack
    r = ask(frappe, "otieno@demo.krcs", "what services are there")
    keys = [s["key"] for s in r["services"]]
    assert r["outcome"] == "info" and "reports" in keys and "surveillance-map" not in keys
