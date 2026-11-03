"""Core data model for the Response Protocol Reference (workplan section 7.1)."""

from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, Field, model_validator


class ProtocolStatus(StrEnum):
    """Lifecycle: Draft -> Public Health Review -> Approved -> Active -> Superseded/Expired.

    Frappe owns the workflow (Response Protocol Reference DocType). Whether an Active record has reached
    the search index is tracked by Frappe from the /admin/reload result, not as a content status.
    """

    DRAFT = "draft"
    PUBLIC_HEALTH_REVIEW = "public_health_review"
    APPROVED = "approved"
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    EXPIRED = "expired"


APPROVED_STATUSES = {ProtocolStatus.APPROVED, ProtocolStatus.ACTIVE}


class ActionStage(StrEnum):
    CASE_DEFINITION = "case_definition"
    IMMEDIATE_ACTION = "immediate_action"
    NOTIFICATION = "notification"
    ISOLATION = "isolation"
    REFERRAL = "referral"
    IPC = "ipc"
    SPECIMEN_COLLECTION = "specimen_collection"
    COMMUNITY_ACTION = "community_action"
    FOLLOW_UP = "follow_up"


class ICD11Code(BaseModel):
    """An ICD-11 MMS entity. WHO's licence requires code, title and URI to travel together."""

    code: str
    title: str
    uri: str


class ProtocolRecord(BaseModel):
    """One action-oriented unit of approved guidance, in one language."""

    protocol_id: str
    title: str
    disease: str
    disease_aliases: list[str] = Field(default_factory=list)
    symptom_keywords: list[str] = Field(default_factory=list)
    # Frappe role names (e.g. "CHP", "Surveillance Officer") allowed to receive this record.
    audience: list[str]
    situation: str
    action_stage: ActionStage
    location_applicability: list[str] = Field(default_factory=lambda: ["national"])
    language: str
    approved_content: str
    source_document: str
    source_section: str
    source_page: str | None = None
    source_version: str
    effective_date: date
    review_date: date | None = None
    approved_by: str | None = None
    approval_date: date | None = None
    status: ProtocolStatus
    # True for development fixtures; the renderer stamps these as not for field use.
    placeholder: bool = False
    # ICD-11 codes for the disease, shown with the answer. The choice of codes is KRCS's, not WHO's.
    icd11: list[ICD11Code] = Field(default_factory=list)

    @model_validator(mode="after")
    def _approval_required(self) -> ProtocolRecord:
        if self.status in APPROVED_STATUSES and not (self.approved_by and self.approval_date):
            raise ValueError(
                f"{self.protocol_id} ({self.language}): status '{self.status}' requires approved_by and approval_date"
            )
        if not self.audience:
            raise ValueError(f"{self.protocol_id}: audience must not be empty")
        return self

    @property
    def key(self) -> str:
        """Unique id of this exact record (protocol, language and version)."""
        return f"{self.protocol_id}:{self.language}:{self.source_version}"

    @property
    def citation(self) -> str:
        parts = [self.source_document, f"Section {self.source_section}"]
        if self.source_page:
            parts.append(f"p. {self.source_page}")
        return ", ".join(parts)
