"""Metadata-first access control (workplan 3.4).

Applied BEFORE retrieval: records a user may not receive are never candidates, so
ranking or threshold bugs cannot leak them.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date

from .models import ProtocolRecord, ProtocolStatus

NATIONAL = "national"


@dataclass(frozen=True)
class AccessContext:
    # All Frappe roles held by the user (frappe.get_roles), as supplied by Frappe.
    roles: tuple[str, ...]
    language: str
    today: date
    location: str | None = None
    fallback_languages: Sequence[str] = ("en",)

    @property
    def languages(self) -> list[str]:
        return [self.language, *(lang for lang in self.fallback_languages if lang != self.language)]


def servability(record: ProtocolRecord, today: date) -> str | None:
    """None if the record may be served today, else the reason it may not."""
    if record.status != ProtocolStatus.ACTIVE:
        return f"status:{record.status}"
    if record.effective_date > today:
        return "not_yet_effective"
    if record.review_date is not None and today > record.review_date:
        # Content past its review date is treated as expired until re-approved.
        return "past_review_date"
    return None


def permission(record: ProtocolRecord, ctx: AccessContext) -> str | None:
    """None if this user may receive the record, else the reason they may not."""
    if not set(ctx.roles) & set(record.audience):
        return "role"
    if record.language not in ctx.languages:
        return "language"
    applicability = {loc.lower() for loc in record.location_applicability}
    if NATIONAL not in applicability and (ctx.location is None or ctx.location.lower() not in applicability):
        return "location"
    return None


@dataclass
class AccessDecision:
    allowed: list[ProtocolRecord]
    denied: dict[str, str]  # record key -> reason

    @property
    def allowed_keys(self) -> set[str]:
        return {r.key for r in self.allowed}

    @property
    def role_denials(self) -> int:
        return sum(1 for reason in self.denied.values() if reason == "role")


def filter_records(records: Iterable[ProtocolRecord], ctx: AccessContext) -> AccessDecision:
    allowed: list[ProtocolRecord] = []
    denied: dict[str, str] = {}
    for record in records:
        reason = servability(record, ctx.today) or permission(record, ctx)
        if reason is None:
            allowed.append(record)
        else:
            denied[record.key] = reason
    return AccessDecision(allowed, denied)
