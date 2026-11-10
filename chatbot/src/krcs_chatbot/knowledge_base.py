"""Frappe Knowledge Base search (docs/frappe_interface.md §2a).

Frappe (`surveillance.knowledge_base` in KRCS-Surveillance-WebApp) is the source of truth for the Knowledge Base:
its content, the disease vocabulary and synonyms, disease detection, the confidence thresholds, and which passages
are Approved, unexpired and visible to an audience and region. This client sends the asker's roles, region and
language, and keeps only passages at or above the configured confidence band. Passages are shown verbatim with
their citation, never rewritten. Anything weaker, and every error, is escalated.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from urllib.parse import urlparse

import httpx

log = logging.getLogger("krcs_chatbot")

DEFAULT_KNOWLEDGE_BASE_METHOD = "surveillance.knowledge_base.search"
DEFAULT_PASSAGE_METHOD = "surveillance.knowledge_base.get_passage"
DEFAULT_VOCABULARY_METHOD = "surveillance.knowledge_base.get_disease_vocabulary"
# Frappe's audience for documents open to every role. Sent when none of the asker's roles is a Knowledge Base
# audience: without an audience Frappe would search as the service account's own role.
ALL_ROLES = "All roles"
# Field names tried, in order, for the passage text and the document title of a result.
TEXT_FIELDS = ("text", "content", "excerpt", "snippet")
TITLE_FIELDS = ("title", "document_title", "document_name")
# Confidence bands, weakest first.
CONFIDENCE_LEVELS = ("low", "medium", "high")
# The service's language codes and the names the search method takes and returns.
LANGUAGE_NAMES = {"en": "English", "sw": "Kiswahili"}
LANGUAGE_CODES = {v.lower(): k for k, v in LANGUAGE_NAMES.items()}
# Error kinds, from Frappe's status codes. "unavailable" and "timeout" are temporary; the rest need a fix.
ERROR_KINDS = {401: "forbidden", 403: "forbidden", 404: "not_found", 417: "invalid_request", 503: "unavailable"}
TEMPORARY_ERRORS = ("unavailable", "timeout")
_TAGS = re.compile(r"<[^>]+>")


def language_code(value: str | None) -> str:
    """ "Kiswahili" / "sw" -> "sw"; unknown -> ""."""
    v = (value or "").strip().lower()
    return v if v in LANGUAGE_NAMES else LANGUAGE_CODES.get(v, "")


def parse_thresholds(raw) -> tuple[float, float] | None:
    """(high, low) cut-offs from Frappe's `confidence_thresholds`: {"high": 0.60, "low": 0.45}. A score at or above
    `high` is "high", at or above `low` is "medium", below is "low". "medium" is accepted as an older name for the
    lower cut-off. None when missing or malformed: the service then never derives a band itself."""
    if not isinstance(raw, dict):
        return None
    high, low = raw.get("high"), raw.get("low", raw.get("medium"))
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (high, low)):
        return None
    if not 0 <= low <= high <= 1:
        return None
    return float(high), float(low)


def _band(score: float | None, thresholds: tuple[float, float] | None) -> str:
    """Confidence band from the score and the thresholds Frappe returned. "" when it cannot be worked out."""
    if score is None or thresholds is None:
        return ""
    high, low = thresholds
    return "high" if score >= high else ("medium" if score >= low else "low")


def _as_list(value) -> tuple[str, ...]:
    if not value:
        return ()
    if isinstance(value, str):
        value = [value]
    return tuple(str(v) for v in value)


def _frappe_message(response: httpx.Response) -> str:
    """Frappe's user-facing error text (`_server_messages`), never its traceback (`exc`)."""
    try:
        body = response.json()
        messages = json.loads(body.get("_server_messages") or "[]")
        first = json.loads(messages[0]) if messages else {}
        text = first.get("message", "") if isinstance(first, dict) else str(first)
    except (ValueError, TypeError, AttributeError, IndexError):
        return ""
    return _TAGS.sub("", text).strip()[:200]


@dataclass(frozen=True)
class KnowledgeBaseHit:
    title: str
    version: str
    section: str
    text: str
    page: int | None = None
    category: str = ""
    diseases: tuple[str, ...] = ()
    score: float | None = None
    document: str = ""
    # Stable passage id (GET get_passage?id=…); empty when Frappe did not send one. Changes on re-indexing.
    id: str = ""
    confidence: str = ""  # "high", "medium", "low" or "" when unknown
    language: str = ""  # "en", "sw" or "" when unknown
    regions: tuple[str, ...] = ()
    review_date: str = ""
    expiry_date: str = ""

    @property
    def key(self) -> str:
        return self.id or f"{self.document or self.title}:{self.version}:{self.section}:{self.page}"

    @property
    def citation(self) -> str:
        parts = [self.title]
        if self.section:
            parts.append(self.section)
        if self.page is not None and self.section != f"Page {self.page}":
            parts.append(f"p. {self.page}")
        return ", ".join(parts)

    def meets(self, min_confidence: str) -> bool:
        """True when the passage's band is at least `min_confidence`. An unknown band never qualifies."""
        if self.confidence not in CONFIDENCE_LEVELS:
            return False
        return CONFIDENCE_LEVELS.index(self.confidence) >= CONFIDENCE_LEVELS.index(min_confidence)

    def expired(self, today: date) -> bool:
        """Frappe never returns expired passages; this is a second check so none is ever shown."""
        return bool(self.expiry_date) and self.expiry_date[:10] < today.isoformat()

    @classmethod
    def from_dict(cls, raw: dict, thresholds: tuple[float, float] | None = None) -> KnowledgeBaseHit | None:
        """None when the result has no title or no text: there is nothing to show or cite."""
        text = next((str(raw[f]).strip() for f in TEXT_FIELDS if raw.get(f)), "")
        title = next((str(raw[f]).strip() for f in TITLE_FIELDS if raw.get(f)), "")
        if not (text and title):
            return None
        page = raw.get("page")
        score = raw.get("score")
        score = float(score) if score is not None else None
        # Frappe's own band is preferred; only without one is it worked out from the returned thresholds.
        confidence = str(raw.get("confidence") or "").strip().lower()
        if confidence not in CONFIDENCE_LEVELS:
            confidence = _band(score, thresholds)
        return cls(
            title=title,
            version=str(raw.get("version") or raw.get("document_version") or ""),
            section=str(raw.get("section") or ""),
            text=text,
            page=int(page) if page not in (None, "") else None,
            category=str(raw.get("category") or ""),
            diseases=_as_list(raw.get("diseases")),
            score=score,
            document=str(raw.get("doc") or raw.get("document") or raw.get("name") or ""),
            id=str(raw.get("id") or ""),
            confidence=confidence,
            language=language_code(raw.get("language")),
            regions=_as_list(raw.get("regions")),
            review_date=str(raw.get("review_date") or ""),
            expiry_date=str(raw.get("expiry_date") or ""),
        )


@dataclass
class KnowledgeBaseResult:
    # Passages at or above the confidence band, in Frappe's order.
    hits: list[KnowledgeBaseHit] = field(default_factory=list)
    # Every passage returned, including weaker ones, for the trace.
    returned: list[KnowledgeBaseHit] = field(default_factory=list)
    # Frappe's disease detection (from its vocabulary and synonyms): the canonical key, e.g. "awd-cholera".
    detected_disease: str | None = None
    detected_disease_name: str | None = None
    # As returned; `thresholds_valid` says whether they could be read.
    confidence_thresholds: dict = field(default_factory=dict)
    thresholds_valid: bool = False
    error: str | None = None
    # "unavailable", "timeout", "forbidden", "not_found", "invalid_request", "malformed" or "error".
    error_kind: str | None = None
    status: int | None = None
    took_ms: int | None = None  # Frappe's own processing time
    # Public actors: Frappe's fixed public template around the top passage (verbatim, safety-checked). Sent as is.
    public_reply: str | None = None
    elapsed_ms: float | None = None  # what the service waited, network included

    @property
    def temporary(self) -> bool:
        """The Knowledge Base is down or slow: the question may succeed later."""
        return self.error_kind in TEMPORARY_ERRORS


class KnowledgeBaseClient:
    """Calls the whitelisted Knowledge Base methods with a Frappe API key. Audience, region, approval and expiry
    filtering are done by Frappe; this client sends the asker's roles, region and language, and keeps only passages
    at or above `min_confidence`."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        api_secret: str,
        timeout: float = 10.0,
        transport: httpx.BaseTransport | None = None,
        method: str = DEFAULT_KNOWLEDGE_BASE_METHOD,
        min_confidence: str = "high",
        audiences: Sequence[str] = (),
        passage_method: str = DEFAULT_PASSAGE_METHOD,
        clock: Callable[[], date] = date.today,
        on_behalf_of: bool = True,
    ) -> None:
        if not (base_url and api_key and api_secret):
            raise ValueError(
                "Knowledge Base search needs KRCS_FRAPPE_URL, KRCS_FRAPPE_API_KEY and KRCS_FRAPPE_API_SECRET"
            )
        if min_confidence not in CONFIDENCE_LEVELS[1:]:
            raise ValueError(f"knowledge_base_min_confidence must be 'high' or 'medium', not {min_confidence!r}")
        host = urlparse(base_url).hostname or ""
        if base_url.startswith("http://") and host not in ("localhost", "127.0.0.1") and not host.endswith(".test"):
            log.warning("Knowledge Base URL is plain HTTP: API keys are sent unencrypted (test keys only)")
        self.client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"token {api_key}:{api_secret}", "Accept": "application/json"},
            timeout=timeout,
            transport=transport,
        )
        self.method = method
        self.passage_method = passage_method
        self.min_confidence = min_confidence
        # Roles the Knowledge Base knows as audiences. Empty = send every role. Frappe answers 417 for an unknown
        # audience, so listing them keeps one unrelated role (e.g. "System Manager") from failing the search.
        self.audiences = tuple(audiences)
        self.clock = clock
        self.on_behalf_of = on_behalf_of

    def audience_param(self, roles: Sequence[str]) -> str:
        """All the asker's roles in one value ("CHP,Nurse"). Never empty: with no qualifying role it is "All roles",
        so Frappe never falls back to the service account's own role."""
        wanted = [r for r in roles if r and r != "Guest" and (not self.audiences or r in self.audiences)]
        return ",".join(dict.fromkeys(wanted)) or ALL_ROLES

    def _params(
        self, roles: Sequence[str], region: str | None, user_ref: str | None = None, request_id: str | None = None
    ) -> dict:
        if self.on_behalf_of and user_ref:
            # Frappe looks the asker up (roles, region, account status); nothing about them is claimed here.
            params = {"on_behalf_of": user_ref}
            if request_id:
                params["correlation_id"] = request_id
            return params
        params = {"audience": self.audience_param(roles)}
        # No region = Frappe's national user (no assigned region): every region. Frappe decides this for the
        # service account, which must therefore have no assigned region (docs/frappe_interface.md §2a).
        if region:
            params["region"] = region
        return params

    def _get(self, method: str, params: dict) -> tuple[object, KnowledgeBaseResult]:
        """One call. Returns (message, result) where result carries the status, timing and any error."""
        result = KnowledgeBaseResult()
        start = time.perf_counter()
        try:
            response = self.client.get(f"/api/method/{method}", params=params)
            result.status = response.status_code
            if response.status_code >= 400:
                kind = ERROR_KINDS.get(response.status_code, "unavailable" if response.status_code >= 500 else "error")
                detail = _frappe_message(response)
                raise _CallError(kind, f"HTTP {response.status_code}" + (f": {detail}" if detail else ""))
            body = response.json()
            if not isinstance(body, dict) or "message" not in body:
                raise _CallError("malformed", "response has no message")
            return body["message"], result
        except _CallError as exc:
            result.error_kind, result.error = exc.kind, str(exc)
        except httpx.TimeoutException as exc:
            result.error_kind, result.error = "timeout", f"timed out: {exc}"
        except httpx.HTTPError as exc:
            result.error_kind, result.error = "unavailable", str(exc) or type(exc).__name__
        except ValueError as exc:
            result.error_kind, result.error = "malformed", f"invalid JSON: {exc}"
        finally:
            result.elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
        return None, result

    def search(
        self,
        query: str,
        roles: Sequence[str],
        limit: int = 5,
        language: str | None = None,
        region: str | None = None,
        user_ref: str | None = None,
        request_id: str | None = None,
    ) -> KnowledgeBaseResult:
        """One call for all the asker's roles and regions. Errors are returned, not raised: the caller escalates."""
        params: dict = {"query": query, "limit": limit, **self._params(roles, region, user_ref, request_id)}
        if language in LANGUAGE_NAMES:
            params["language"] = LANGUAGE_NAMES[language]
        message, result = self._get(self.method, params)
        if result.error is None and not isinstance(message, dict):
            result.error_kind, result.error = "malformed", "search response is not an object"
        if result.error is not None:
            self._log("search", result, 0)
            return result

        items = message.get("results") or []
        raw_thresholds = message.get("confidence_thresholds")
        thresholds = parse_thresholds(raw_thresholds)
        result.confidence_thresholds = raw_thresholds if isinstance(raw_thresholds, dict) else {}
        result.thresholds_valid = thresholds is not None
        if thresholds is None:
            log.warning("Knowledge Base returned missing or malformed confidence_thresholds: %r", raw_thresholds)
        public = message.get("public")
        if isinstance(public, dict) and isinstance(public.get("reply"), str) and items:
            result.public_reply = public["reply"]
        took = message.get("took_ms")
        result.took_ms = int(took) if isinstance(took, (int, float)) else None
        detected = message.get("detected_disease")
        if isinstance(detected, dict):
            result.detected_disease = str(detected.get("key") or "") or None
            result.detected_disease_name = str(detected.get("name") or "") or None
        elif detected:
            result.detected_disease = str(detected)

        result.returned = [
            h for h in (KnowledgeBaseHit.from_dict(i, thresholds) for i in items if isinstance(i, dict)) if h
        ]
        if items and not result.returned:
            log.warning("Knowledge Base returned %d result(s) without a title or text; none can be shown", len(items))
        result.hits = [h for h in result.returned if h.meets(self.min_confidence) and not self._expired(h)][:limit]
        self._log("search", result, len(result.returned))
        return result

    def get_passage(
        self,
        passage_id: str,
        roles: Sequence[str],
        region: str | None = None,
        user_ref: str | None = None,
        request_id: str | None = None,
    ) -> KnowledgeBaseResult:
        """Fetch one passage by the id search returned, with the same audience and region. Frappe re-checks
        approval, audience, region and expiry; 404 means it is no longer available to this asker."""
        if not passage_id:
            return KnowledgeBaseResult(error="no passage id", error_kind="invalid_request")
        message, result = self._get(
            self.passage_method, {"id": passage_id, **self._params(roles, region, user_ref, request_id)}
        )
        if result.error is None:
            hit = KnowledgeBaseHit.from_dict(message) if isinstance(message, dict) else None
            if hit is None:
                result.error_kind, result.error = "malformed", "passage has no title or text"
            elif self._expired(hit):
                result.returned = [hit]
                result.error_kind, result.error = "not_found", "passage has expired"
            else:
                result.returned = result.hits = [hit]
        self._log("get_passage", result, len(result.returned))
        return result

    def _expired(self, hit: KnowledgeBaseHit) -> bool:
        if hit.expired(self.clock()):
            log.warning("Knowledge Base returned expired passage %s (expiry %s); not shown", hit.key, hit.expiry_date)
            return True
        return False

    @staticmethod
    def _log(call: str, result: KnowledgeBaseResult, returned: int) -> None:
        # No query text or user details: the Chatbot Query Log in Frappe holds those.
        if result.error:
            log.warning(
                "knowledge_base %s failed kind=%s status=%s elapsed_ms=%s: %s",
                call,
                result.error_kind,
                result.status,
                result.elapsed_ms,
                result.error,
            )
        else:
            log.info(
                "knowledge_base %s ok returned=%d shown=%d took_ms=%s elapsed_ms=%s",
                call,
                returned,
                len(result.hits),
                result.took_ms,
                result.elapsed_ms,
            )


class _CallError(Exception):
    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


def vocabulary_aliases(entries) -> dict:
    """The `diseases` block of the alias data, from Frappe's get_disease_vocabulary: each disease matched by its key,
    its name, the parts of a combined name ("Acute Watery Diarrhoea / Cholera"), and its synonyms."""
    if not isinstance(entries, list):
        raise ValueError("disease vocabulary is not a list")
    diseases: dict = {}
    for e in entries:
        key = str(e.get("key") or "").strip() if isinstance(e, dict) else ""
        if not key:
            log.warning("disease vocabulary entry without a key skipped: %r", e)
            continue
        name = str(e.get("name") or "").strip()
        parts = [p.strip() for p in re.split(r"[/(),]", name) if p.strip()]
        synonyms = [str(s).strip() for s in (e.get("synonyms") or []) if str(s).strip()]
        diseases[key] = {
            "label": name or key,
            "aliases": [a for a in dict.fromkeys([key, name, *parts, *synonyms]) if a],
        }
    return diseases
