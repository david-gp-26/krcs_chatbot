"""Request building and record shaping for the demo's `ask` endpoint (docs/frappe_interface.md §3)."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass

from .payload import protocol_docname

SUPPORTED_LANGUAGES = ("en", "sw")
# Frappe's automatic roles carry no meaning for protocol access.
IGNORED_ROLES = {"All", "Guest", "Desk User"}

# Fixed text used when the retrieval service cannot be reached. Never generated.
SERVICE_UNAVAILABLE = {
    "en": (
        "The guidance service is not available right now, so I have not answered. "
        "Your question has been passed to {contact}. "
        "If this is an emergency, follow your usual emergency reporting procedure."
    ),
    "sw": (
        "Huduma ya miongozo haipatikani kwa sasa, kwa hivyo sijajibu. "
        "Swali lako limetumwa kwa {contact}. "
        "Ikiwa ni dharura, fuata utaratibu wako wa kawaida wa kuripoti dharura."
    ),
}

# Fixed text when a count query from the service cannot be run (rejected by validation, or a database error).
COUNT_FAILED = {
    "en": "I could not count the reports just now. Please try again later or use the Reports page.",
    "sw": "Sikuweza kuhesabu ripoti kwa sasa. Tafadhali jaribu tena baadaye au tumia ukurasa wa Ripoti.",
}


@dataclass
class UserContext:
    user: str
    roles: list[str]
    language: str | None
    region: str | None
    # capabilities.get_user_capabilities(user) in the real app.
    capabilities: list[str] | None = None


def user_language(frappe_language: str | None) -> str | None:
    code = (frappe_language or "").split("-")[0].lower()
    return code if code in SUPPORTED_LANGUAGES else None


def clean_roles(roles: list[str]) -> list[str]:
    return sorted({r for r in roles if r not in IGNORED_ROLES})


def build_chat_request(
    ctx: UserContext, message: str, language: str | None = None, selected_protocol_id: str | None = None
) -> dict:
    lang = user_language(language) or ctx.language
    return {
        "message": message.strip()[:2000],
        "roles": ctx.roles or ["Guest"],
        "language": lang,
        "location": ctx.region,
        "selected_protocol_id": selected_protocol_id or None,
        "user_ref": ctx.user,
        "request_id": uuid.uuid4().hex,
        "capabilities": sorted(ctx.capabilities) if ctx.capabilities is not None else None,
    }


def fallback_response(request: dict, contact: str) -> dict:
    """Same shape as the service's /chat response, for when the service is unreachable."""
    language = request.get("language") or "en"
    return {
        "request_id": request["request_id"],
        "route": "protocol_query",
        "outcome": "escalate",
        "reason": "service_unavailable",
        "language": language,
        "message": SERVICE_UNAVAILABLE.get(language, SERVICE_UNAVAILABLE["en"]).format(contact=contact),
        "escalate": True,
        "protocol": None,
        "options": [],
        "confidence": None,
        "latency_ms": 0,
        "trace": {},
    }


def query_log_fields(ctx: UserContext, channel: str, message: str, response: dict, service_error: str | None) -> dict:
    p = response.get("protocol")
    return {
        "request_id": response["request_id"],
        "user": ctx.user,
        "channel": channel,
        "message": message,
        "user_roles": ", ".join(ctx.roles),
        "region": ctx.region,
        "language": response.get("language"),
        "route": response.get("route"),
        "outcome": response.get("outcome"),
        "reason": response.get("reason"),
        "protocol": protocol_docname(p["protocol_id"], p["language"], p["source_version"]) if p else None,
        "confidence": response.get("confidence"),
        "options": json.dumps(response.get("options") or []),
        "report_query": json.dumps(response["query"]) if response.get("query") else None,
        "reply": response.get("message"),
        "corpus_version": (response.get("trace") or {}).get("corpus_version"),
        "trace": json.dumps(response.get("trace") or {}),
        "latency_ms": response.get("latency_ms"),
        "service_error": service_error,
    }


def escalation_fields(ctx: UserContext, channel: str, message: str, response: dict, query_log: str) -> dict | None:
    if response.get("outcome") != "escalate":
        return None
    return {
        "query_log": query_log,
        "user": ctx.user,
        "channel": channel,
        "message": message,
        "language": response.get("language"),
        "reason": response.get("reason"),
        "region": ctx.region,
        "status": "Open",
    }


def public_response(response: dict, query_log: str) -> dict:
    """What the clients (web, mobile, WhatsApp) receive. Scores and trace stay in the log."""
    p = response.get("protocol")
    return {
        "query_log": query_log,
        "outcome": response.get("outcome"),
        "route": response.get("route"),
        "language": response.get("language"),
        "message": response.get("message"),
        "escalated": response.get("outcome") == "escalate",
        "options": response.get("options") or [],
        # App services offered in an "info" reply, for links or buttons.
        "services": [{k: s[k] for k in ("key", "label", "link")} for s in response.get("services") or []],
        # For "count": the filled-in numbers, e.g. for the web AI Data Assistant's table.
        "count": response.get("count"),
        "protocol": {
            "protocol_id": p["protocol_id"],
            "title": p["title"],
            "citation": p["citation"],
            "version": p["source_version"],
            "sample_content": p["placeholder"],
            "icd11": p.get("icd11") or [],
        }
        if p
        else None,
    }


def parse_helpful(value) -> str:
    """Frappe passes form values as strings. Returns the Select value: Yes, No or ''."""
    if value in (None, ""):
        return ""
    if isinstance(value, str):
        value = value.strip().lower() in ("1", "true", "yes", "y")
    return "Yes" if value else "No"
