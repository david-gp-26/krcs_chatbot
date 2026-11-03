"""Translation between Frappe-style documents and the corpus payload (docs/frappe_interface.md §2)."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime

STATUS_TO_SERVICE = {
    "Draft": "draft",
    "Public Health Review": "public_health_review",
    "Approved": "approved",
    "Active": "active",
    "Superseded": "superseded",
    "Expired": "expired",
}
STATUS_FROM_SERVICE = {v: k for k, v in STATUS_TO_SERVICE.items()}

STAGE_TO_SERVICE = {
    "Case Definition": "case_definition",
    "Immediate Action": "immediate_action",
    "Notification": "notification",
    "Isolation": "isolation",
    "Referral": "referral",
    "Infection Prevention and Control": "ipc",
    "Specimen Collection": "specimen_collection",
    "Community Action": "community_action",
    "Follow-up": "follow_up",
}
STAGE_FROM_SERVICE = {v: k for k, v in STAGE_TO_SERVICE.items()}

TERM_DISEASE = "Disease"
TERM_UNSUPPORTED = "Unsupported Disease"
TERM_STAGE = "Action Stage"

# Fields copied 1:1 between the Response Protocol Reference document and the service record.
PLAIN_FIELDS = (
    "protocol_id",
    "title",
    "disease",
    "situation",
    "language",
    "approved_content",
    "source_document",
    "source_section",
    "source_page",
    "source_version",
    "approved_by",
)
DATE_FIELDS = ("effective_date", "review_date", "approval_date")


def protocol_docname(protocol_id: str, language: str, source_version: str) -> str:
    """Document name used by the demo: `{protocol_id}-{language}-{source_version}`."""
    return f"{protocol_id}-{language}-{source_version}"


def _lines(value: str | None) -> list[str]:
    return [line.strip() for line in (value or "").splitlines() if line.strip()]


def _iso(value) -> str | None:
    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def protocol_to_service(doc: dict, roles: list[str], regions: list[str]) -> dict:
    record = {f: doc.get(f) for f in PLAIN_FIELDS}
    record |= {f: _iso(doc.get(f)) for f in DATE_FIELDS}
    record |= {
        "disease_aliases": _lines(doc.get("disease_aliases")),
        "symptom_keywords": _lines(doc.get("symptom_keywords")),
        "audience": sorted(roles),
        "location_applicability": sorted(regions) or ["national"],
        "action_stage": STAGE_TO_SERVICE[doc["action_stage"]],
        "status": STATUS_TO_SERVICE[doc["status"]],
        "placeholder": bool(doc.get("is_sample")),
        "icd11": [{f: row[f] for f in ("code", "title", "uri")} for row in doc.get("icd11") or []],
    }
    return record


def terms_to_aliases(terms: list[dict], disease_labels: dict[str, str] | None = None) -> dict:
    """disease_labels: display name per disease key (in Frappe, Alert Threshold Config.disease_name)."""
    labels = disease_labels or {}
    diseases: dict[str, list[str]] = defaultdict(list)
    unsupported: dict[str, list[str]] = defaultdict(list)
    stages: dict[str, list[str]] = defaultdict(list)
    for t in terms:
        canonical, phrase = t["canonical"].strip(), t["phrase"].strip()
        if t["term_type"] == TERM_DISEASE:
            diseases[canonical.lower()].append(phrase)
        elif t["term_type"] == TERM_UNSUPPORTED:
            unsupported[canonical.lower()].append(phrase)
        elif t["term_type"] == TERM_STAGE:
            stages[STAGE_TO_SERVICE.get(canonical, canonical)].append(phrase)
    return {
        "diseases": {
            d: {"aliases": v} | ({"label": labels[d]} if labels.get(d) else {}) for d, v in sorted(diseases.items())
        },
        "unsupported_diseases": dict(sorted(unsupported.items())),
        "stage_keywords": dict(sorted(stages.items())),
    }


def build_corpus_payload(
    protocols: list[dict],
    audience_rows: list[dict],
    region_rows: list[dict],
    terms: list[dict],
    settings: dict,
    disease_labels: dict[str, str] | None = None,
    app: dict | None = None,
) -> dict:
    """Corpus payload (docs/frappe_interface.md §2).

    protocols: Response Protocol Reference rows; audience_rows / region_rows: child rows with `parent`.
    app: the service directory and places (§2b); left out when None.
    """
    roles_by_parent: dict[str, list[str]] = defaultdict(list)
    for row in audience_rows:
        roles_by_parent[row["parent"]].append(row["role"])
    regions_by_parent: dict[str, list[str]] = defaultdict(list)
    for row in region_rows:
        regions_by_parent[row["parent"]].append(row["region"])
    return {
        "protocols": [
            protocol_to_service(p, roles_by_parent[p["name"]], regions_by_parent[p["name"]])
            for p in sorted(protocols, key=lambda p: p["name"])
        ],
        "aliases": terms_to_aliases(terms, disease_labels),
        "settings": {k: v for k, v in settings.items() if v},
    } | ({"app": {k: v for k, v in app.items() if not k.startswith("_")}} if app else {})


# Seeding helpers (sample import, demo).


def service_record_to_doc(record: dict) -> dict:
    """Service-format record -> Response Protocol Reference document fields (child tables included)."""
    doc = {f: record.get(f) for f in PLAIN_FIELDS + DATE_FIELDS}
    doc |= {
        "doctype": "Response Protocol Reference",
        "name": protocol_docname(record["protocol_id"], record["language"], record["source_version"]),
        "disease_aliases": "\n".join(record.get("disease_aliases", [])),
        "symptom_keywords": "\n".join(record.get("symptom_keywords", [])),
        "action_stage": STAGE_FROM_SERVICE[record["action_stage"]],
        "status": STATUS_FROM_SERVICE[record["status"]],
        "is_sample": 1 if record.get("placeholder") else 0,
        "audience": [{"role": r} for r in record["audience"]],
        "regions": [{"region": r} for r in record.get("location_applicability", []) if r != "national"],
        "icd11": [dict(c) for c in record.get("icd11", [])],
    }
    return doc


def alias_file_labels(aliases: dict) -> dict[str, str]:
    return {d: v["label"] for d, v in aliases.get("diseases", {}).items() if v.get("label")}


def alias_file_to_terms(aliases: dict) -> list[dict]:
    terms = []
    for disease, v in aliases.get("diseases", {}).items():
        terms += [{"term_type": TERM_DISEASE, "canonical": disease, "phrase": p} for p in v["aliases"]]
    for disease, phrases in aliases.get("unsupported_diseases", {}).items():
        terms += [{"term_type": TERM_UNSUPPORTED, "canonical": disease, "phrase": p} for p in phrases]
    for stage, phrases in aliases.get("stage_keywords", {}).items():
        terms += [{"term_type": TERM_STAGE, "canonical": STAGE_FROM_SERVICE[stage], "phrase": p} for p in phrases]
    return terms
