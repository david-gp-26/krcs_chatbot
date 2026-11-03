import pytest
from fastapi.testclient import TestClient

from krcs_chatbot.api import create_app
from krcs_chatbot.config import Settings
from krcs_chatbot.pipeline import ResponseSupportPipeline
from krcs_chatbot.sources import FileCorpusSource

from .conftest import TODAY

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def client(settings):
    s = Settings(service_token=TOKEN, refresh_seconds=0)
    p = ResponseSupportPipeline(
        s, clock=lambda: TODAY, source=FileCorpusSource(settings.corpus_path, settings.aliases_path)
    )
    with TestClient(create_app(p, s)) as c:
        yield c


def test_health_open_and_ready_after_startup_load(client):
    assert client.get("/health").json() == {"status": "ok"}
    ready = client.get("/ready").json()
    assert ready["status"] == "ready" and ready["source"] == "file" and ready["records"] == 120
    assert ready["diseases"] == [
        "afp-polio",
        "anthrax",
        "awd-cholera",
        "covid-sari",
        "malaria",
        "measles",
        "meningococcal-meningitis",
        "rabies",
        "rift-valley-fever",
        "vhf",
        "yellow-fever",
    ]


def test_requires_service_token(client):
    body = {"message": "cholera", "roles": ["CHP"]}
    assert client.post("/chat", json=body).status_code == 401
    assert client.post("/chat", json=body, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.post("/chat", json=body, headers=AUTH).status_code == 200
    assert client.post("/admin/reload").status_code == 401


def test_chat_answer_with_trace(client):
    r = client.post(
        "/chat", json={"message": "What should I do if I suspect cholera?", "roles": ["CHP"]}, headers=AUTH
    ).json()
    assert r["outcome"] == "answer" and not r["escalate"]
    assert r["protocol"]["protocol_id"] == "cholera_immediate_action"
    assert r["protocol"]["placeholder"] is True
    assert r["trace"]["diseases"] == ["awd-cholera"] and r["trace"]["stages"] == ["immediate_action"]
    assert r["trace"]["corpus_version"] == client.get("/ready").json()["corpus_version"]
    assert r["trace"]["top"][0]["protocol_id"] == "cholera_immediate_action"


def test_chat_clarify_returns_numbered_options(client):
    r = client.post("/chat", json={"message": "surua", "roles": ["CHP"], "language": "sw"}, headers=AUTH).json()
    assert r["outcome"] == "clarify"
    assert [o["number"] for o in r["options"]] == list(range(1, len(r["options"]) + 1))


def test_chat_escalate_flag(client):
    r = client.post("/chat", json={"message": "mpox symptoms", "roles": ["CHP"]}, headers=AUTH).json()
    assert r["outcome"] == "escalate" and r["escalate"] is True


def test_roles_required(client):
    assert client.post("/chat", json={"message": "cholera", "roles": []}, headers=AUTH).status_code == 422


def test_unknown_role_gets_nothing(client):
    r = client.post(
        "/chat", json={"message": "What should I do if I suspect cholera?", "roles": ["Guest"]}, headers=AUTH
    ).json()
    assert r["outcome"] == "escalate" and r["protocol"] is None


def test_retrieve_protocol(client):
    r = client.post(
        "/retrieve-protocol", json={"query": "kipindupindu nifanye nini", "roles": ["CHP"], "k": 3}, headers=AUTH
    ).json()
    assert r["diseases"] == ["awd-cholera"] and r["stages"] == ["immediate_action"]
    assert r["results"][0]["protocol_id"] == "cholera_immediate_action"
    assert len(r["results"]) == 3


def test_reload_is_idempotent_for_same_corpus(client):
    before = client.get("/ready").json()
    after = client.post("/admin/reload", headers=AUTH).json()
    assert after["corpus_version"] == before["corpus_version"]


def test_not_ready_without_corpus(settings):
    class Down:
        name = "frappe"

        def load(self):
            raise ConnectionError("frappe unreachable")

    s = Settings(refresh_seconds=0)
    with TestClient(create_app(ResponseSupportPipeline(s, source=Down()), s)) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/ready").status_code == 503
        assert c.post("/chat", json={"message": "cholera", "roles": ["CHP"]}).status_code == 503
        assert c.post("/admin/reload").status_code == 502
