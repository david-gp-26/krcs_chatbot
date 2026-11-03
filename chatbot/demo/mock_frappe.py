"""A stand-in for the KRCS Frappe `surveillance` app, for local demos only.

It implements the Frappe side of docs/frappe_interface.md with in-memory lists instead of
DocTypes and a demo-user picker instead of sign-in. The real implementation belongs to
KRCS-Surveillance-WebApp; endpoint paths here are the defaults the interface suggests.
"""

from __future__ import annotations

import os
import random
import sys
import threading
from datetime import date, datetime, timedelta
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "demo"))

import json  # noqa: E402

from frappe_side import lifecycle  # noqa: E402
from frappe_side.core import (  # noqa: E402
    COUNT_FAILED,
    UserContext,
    build_chat_request,
    clean_roles,
    escalation_fields,
    fallback_response,
    parse_helpful,
    public_response,
    query_log_fields,
)
from frappe_side.payload import (  # noqa: E402
    alias_file_labels,
    alias_file_to_terms,
    build_corpus_payload,
    service_record_to_doc,
)
from frappe_side.reports import QueryRejected, fill_count_message, run_query  # noqa: E402
from frappe_side.service_client import RetrievalClient, RetrievalServiceError  # noqa: E402

SERVICE_URL = os.environ.get("DEMO_SERVICE_URL", "http://127.0.0.1:8100")
SERVICE_TOKEN = os.environ.get("DEMO_SERVICE_TOKEN", "")
API_KEY = os.environ.get("DEMO_FRAPPE_API_KEY", "demo-key")
API_SECRET = os.environ.get("DEMO_FRAPPE_API_SECRET", "demo-secret")
ESCALATION_CONTACT = "the sub-county surveillance officer (demo)"

# Capabilities as Role Capability records would grant them (surveillance/capabilities.py keys).
USERS = {
    "amina@demo.krcs": {
        "full_name": "Amina Hassan",
        "roles": ["CHP", "All"],
        "language": "sw",
        "region": "Garissa",
        "capabilities": ["create_reports", "use_knowledge_base"],
    },
    "otieno@demo.krcs": {
        "full_name": "Brian Otieno",
        "roles": ["Facility Health Worker", "All"],
        "language": "en",
        "region": "Kisumu",
        "capabilities": ["create_reports", "view_reports", "view_alerts", "use_knowledge_base"],
    },
    "wanjiru@demo.krcs": {
        "full_name": "Grace Wanjiru",
        "roles": ["Surveillance Officer", "All"],
        "language": "en",
        "region": "Nairobi",
        "capabilities": [
            "create_reports",
            "view_reports",
            "view_alerts",
            "investigate_alerts",
            "view_surveillance_map",
            "view_analytics",
            "view_response_protocols",
            "use_knowledge_base",
        ],
    },
    "community@demo.krcs": {
        "full_name": "WhatsApp community reporter",
        "roles": ["All"],
        "language": "en",
        "region": None,
        "capabilities": [],
    },
}


def sample_case_reports(diseases: list[str], n: int = 160, seed: int = 7) -> list[dict]:
    """Made-up Case Report rows over the last 120 days, for the count demo. Not real data."""
    rng = random.Random(seed)
    today = date.today()
    regions = ["Garissa", "Kisumu", "Nairobi", "Turkana", "Mombasa", "Kakamega"]
    rows = []
    for i in range(n):
        created = today - timedelta(days=int(rng.triangular(0, 120, 0)))
        rows.append(
            {
                "name": f"RPT-{i + 1:03d}",
                "creation": f"{created.isoformat()} 09:00:00",
                "suspected_disease": rng.choice([*diseases, None]),
                "region": rng.choice(regions),
                "channel": rng.choice(["Mobile", "Mobile", "WhatsApp", "SMS", "USSD", "Web"]),
                "status": rng.choice(["Submitted", "Submitted", "Reviewed", "Linked", "Investigating", "Closed"]),
                "severity": rng.choice(["Low", "Moderate", "Moderate", "Critical"]),
                "signal_type": rng.choice(
                    ["Community Signal", "Community Signal", "Facility Signal", "Suspected Outbreak"]
                ),
            }
        )
    return rows


class DemoDB:
    """In-memory replacement for the Frappe tables the chatbot module uses."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        corpus = json.loads((REPO / "data" / "response_protocol_reference.json").read_text(encoding="utf-8"))
        aliases = json.loads((REPO / "data" / "disease_aliases.json").read_text(encoding="utf-8"))
        self.protocols: dict[str, dict] = {}
        for record in corpus["protocols"]:
            doc = service_record_to_doc(record)
            self.protocols[doc["name"]] = doc
        self.terms = [{**t, "enabled": 1} for t in alias_file_to_terms(aliases)]
        self.disease_labels = alias_file_labels(aliases)
        self.query_logs: list[dict] = []
        self.escalations: list[dict] = []
        self.feedback: list[dict] = []
        self.case_reports = sample_case_reports(sorted(aliases["diseases"]))
        # Built from the sidebar, routes, capabilities and Region records in the real app.
        self.app = json.loads((REPO / "data" / "app_reference.json").read_text(encoding="utf-8"))
        self.sync: dict = {
            "last_sync_at": None,
            "last_sync_status": "never",
            "corpus_version": None,
            "indexed_records": 0,
        }

    def corpus_payload(self) -> dict:
        active = [p for p in self.protocols.values() if p["status"] == lifecycle.ACTIVE]
        audience = [{"parent": p["name"], "role": r["role"]} for p in active for r in p["audience"]]
        regions = [{"parent": p["name"], "region": r["region"]} for p in active for r in p["regions"]]
        terms = [t for t in self.terms if t["enabled"]]
        return build_corpus_payload(
            active, audience, regions, terms, {"escalation_contact": ESCALATION_CONTACT}, self.disease_labels, self.app
        )


db = DemoDB()
client = RetrievalClient(SERVICE_URL, SERVICE_TOKEN, timeout=8)
app = FastAPI(title="Mock Frappe (KRCS surveillance) - demo only")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _user_context(user: str) -> UserContext:
    u = USERS.get(user)
    if u is None:
        raise HTTPException(403, "unknown demo user")
    return UserContext(user, clean_roles(u["roles"]), u["language"], u["region"], u.get("capabilities"))


def notify_service_reload() -> None:
    """Mirror of api.notify_service_reload."""
    try:
        status = client.reload()
    except RetrievalServiceError as exc:
        db.sync |= {"last_sync_at": _now(), "last_sync_status": f"Failed: {exc}"[:140]}
        return
    db.sync = {
        "last_sync_at": _now(),
        "last_sync_status": "OK",
        "corpus_version": status.get("corpus_version"),
        "indexed_records": status.get("records") or 0,
    }


# The Frappe-side endpoints of docs/frappe_interface.md.


@app.get("/api/method/surveillance.chatbot.api.get_retrieval_corpus")
def get_retrieval_corpus(authorization: str = Header(default="")) -> dict:
    if authorization != f"token {API_KEY}:{API_SECRET}":
        raise HTTPException(403, "service user API key required")
    with db.lock:
        return {"message": db.corpus_payload()}


class AskIn(BaseModel):
    message: str = ""
    language: str | None = None
    selected_protocol_id: str | None = None
    channel: str = "Mobile"


@app.post("/api/method/surveillance.chatbot.api.ask")
def ask(body: AskIn, x_demo_user: str = Header(...)) -> dict:
    """Mirror of api.ask_for_user. The demo user header stands in for the Frappe session."""
    ctx = _user_context(x_demo_user)
    request = build_chat_request(ctx, body.message, body.language, body.selected_protocol_id)
    error = None
    try:
        response = client.chat(request)
    except RetrievalServiceError as exc:
        error = str(exc)[:1000]
        response = fallback_response(request, ESCALATION_CONTACT)
    if response.get("outcome") == "count":
        error = fill_count(response) or error
    with db.lock:
        name = f"CQL-{len(db.query_logs) + 1:05d}"
        log = {"name": name, "creation": _now(), **query_log_fields(ctx, body.channel, body.message, response, error)}
        db.query_logs.append(log)
        esc = escalation_fields(ctx, body.channel, body.message, response, name)
        if esc:
            db.escalations.append(
                {"name": f"CBE-{date.today().year}-{len(db.escalations) + 1:05d}", "creation": _now(), **esc}
            )
    return {"message": public_response(response, name)}


def fill_count(response: dict) -> str | None:
    """Mirror of the count step (docs/frappe_interface.md §3a): run the query as the user and fill the message.
    The real app also re-checks view_reports and lets frappe.get_list apply the user's permissions."""
    try:
        with db.lock:
            total, groups = run_query(response["query"], db.case_reports)
    except QueryRejected as exc:
        response["message"] = COUNT_FAILED.get(response.get("language"), COUNT_FAILED["en"])
        return f"count query rejected: {exc}"
    label = db.disease_labels.get if response["query"].get("group_by") == "suspected_disease" else (lambda v: v)
    response["message"] = fill_count_message(response["message"], total, groups, lambda v: label(v) or v)
    response["count"] = {
        "total": total,
        "group_by": response["query"].get("group_by"),
        "rows": [{"value": v or None, "count": c} for v, c in groups],
    }
    return None


class FeedbackIn(BaseModel):
    query_log: str
    helpful: bool | str | None = None
    comment: str | None = None


@app.post("/api/method/surveillance.chatbot.api.submit_feedback")
def submit_feedback(body: FeedbackIn, x_demo_user: str = Header(...)) -> dict:
    with db.lock:
        log = next((q for q in db.query_logs if q["name"] == body.query_log), None)
        if log is None or log["user"] != x_demo_user:
            raise HTTPException(403, "You can only give feedback on your own questions.")
        fb = {
            "name": f"CBF-{len(db.feedback) + 1:05d}",
            "query_log": log["name"],
            "user": x_demo_user,
            "helpful": parse_helpful(body.helpful),
            "comment": (body.comment or "")[:2000],
            "creation": _now(),
        }
        db.feedback.append(fb)
    return {"message": {"name": fb["name"]}}


# Demo-only views and actions (Frappe desk would provide these).


@app.get("/demo/users")
def demo_users() -> dict:
    return {
        u: {
            "full_name": v["full_name"],
            "roles": clean_roles(v["roles"]),
            "language": v["language"],
            "region": v["region"],
            "capabilities": v.get("capabilities", []),
        }
        for u, v in USERS.items()
    }


@app.get("/demo/state")
def demo_state() -> dict:
    with db.lock:
        protocols = [
            {k: p[k] for k in ("name", "protocol_id", "title", "language", "status", "source_version", "review_date")}
            | {"audience": [r["role"] for r in p["audience"]]}
            for p in sorted(db.protocols.values(), key=lambda p: (p["protocol_id"], p["language"]))
        ]
        return {
            "query_logs": list(reversed(db.query_logs[-50:])),
            "escalations": list(reversed(db.escalations[-50:])),
            "feedback": list(reversed(db.feedback[-50:])),
            "protocols": protocols,
            "sync": db.sync,
            "transitions": {k or "": sorted(v) for k, v in lifecycle.TRANSITIONS.items()},
        }


class StatusIn(BaseModel):
    status: str


@app.post("/demo/protocols/{name}/status")
def set_protocol_status(name: str, body: StatusIn) -> dict:
    """Mirror of ResponseProtocol.validate/on_update, acting as a Protocol Approver."""
    with db.lock:
        doc = db.protocols.get(name)
        if doc is None:
            raise HTTPException(404, "protocol not found")
        old = doc["status"]
        try:
            lifecycle.check_transition(old, body.status, is_approver=True)
        except lifecycle.LifecycleError as exc:
            raise HTTPException(400, str(exc)) from exc
        doc["status"] = body.status
        if body.status == lifecycle.APPROVED:
            doc["approved_by"], doc["approval_date"] = "approver@demo.krcs", date.today().isoformat()
        if body.status == lifecycle.DRAFT:
            doc["approved_by"] = doc["approval_date"] = None
        if body.status == lifecycle.ACTIVE:
            for other in db.protocols.values():
                if (
                    other is not doc
                    and other["status"] == lifecycle.ACTIVE
                    and other["protocol_id"] == doc["protocol_id"]
                    and other["language"] == doc["language"]
                ):
                    other["status"] = lifecycle.SUPERSEDED
        touched_active = lifecycle.ACTIVE in (old, body.status)
    if touched_active:
        notify_service_reload()
    return {"name": name, "status": body.status, "sync": db.sync}


@app.post("/demo/sync")
def demo_sync() -> dict:
    notify_service_reload()
    return db.sync


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")
