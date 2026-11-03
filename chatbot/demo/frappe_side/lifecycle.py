"""Protocol lifecycle rules the demo applies (workplan 3.6). The real rules live in the Frappe app.

Draft -> Public Health Review -> Approved -> Active -> Superseded | Expired
"""

from __future__ import annotations

DRAFT = "Draft"
REVIEW = "Public Health Review"
APPROVED = "Approved"
ACTIVE = "Active"
SUPERSEDED = "Superseded"
EXPIRED = "Expired"

TRANSITIONS: dict[str | None, set[str]] = {
    None: {DRAFT},
    DRAFT: {REVIEW},
    REVIEW: {DRAFT, APPROVED},
    APPROVED: {ACTIVE, DRAFT},
    ACTIVE: {SUPERSEDED, EXPIRED},
    SUPERSEDED: set(),
    EXPIRED: set(),
}

# Moving INTO these statuses needs the Protocol Approver role.
APPROVER_ONLY = {APPROVED, ACTIVE}
# Content of documents in these statuses is frozen; changes need a new version.
LOCKED = {APPROVED, ACTIVE, SUPERSEDED, EXPIRED}
CONTENT_FIELDS = (
    "protocol_id",
    "title",
    "disease",
    "language",
    "action_stage",
    "situation",
    "disease_aliases",
    "symptom_keywords",
    "approved_content",
    "source_document",
    "source_section",
    "source_page",
    "source_version",
    "effective_date",
    "review_date",
    "audience",
    "regions",
)


class LifecycleError(ValueError):
    pass


class ApproverRequired(LifecycleError):
    pass


def check_transition(old: str | None, new: str, *, is_approver: bool) -> None:
    if old == new:
        return
    if new not in TRANSITIONS.get(old, set()):
        raise LifecycleError(f"A protocol cannot move from {old or 'new'} to {new}.")
    if new in APPROVER_ONLY and not is_approver:
        raise ApproverRequired(f"Only a Protocol Approver can move a protocol to {new}.")


def changed_locked_fields(old_status: str | None, before: dict, after: dict) -> list[str]:
    """Content fields edited on a locked document. Child tables are compared as sorted value lists."""
    if old_status not in LOCKED:
        return []

    def norm(value):
        if isinstance(value, list):
            return sorted(str(next(iter(row.values()))) if isinstance(row, dict) else str(row) for row in value)
        return "" if value is None else str(value)

    return [f for f in CONTENT_FIELDS if norm(before.get(f)) != norm(after.get(f))]
