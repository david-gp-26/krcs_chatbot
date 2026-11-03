from datetime import date

import pytest

from krcs_chatbot.access import AccessContext, filter_records, permission, servability
from krcs_chatbot.corpus import CorpusError, validate_corpus
from krcs_chatbot.models import ProtocolRecord

from .conftest import TODAY


def by_id(records, protocol_id, language="en"):
    return next(r for r in records if r.protocol_id == protocol_id and r.language == language)


def test_restricted_protocol_hidden_from_chp(records):
    rec = by_id(records, "cholera_specimen_collection")
    assert permission(rec, AccessContext(("CHP",), "en", TODAY)) == "role"
    assert permission(rec, AccessContext(("Facility Health Worker",), "en", TODAY)) is None


def test_any_matching_role_grants_access(records):
    rec = by_id(records, "cholera_specimen_collection")
    assert permission(rec, AccessContext(("CHP", "Surveillance Officer"), "en", TODAY)) is None


def test_no_roles_no_access(records):
    rec = by_id(records, "cholera_referral")
    assert permission(rec, AccessContext((), "en", TODAY)) == "role"


def test_draft_and_past_review_are_not_servable(records):
    assert servability(by_id(records, "measles_isolation"), TODAY) == "status:draft"
    assert servability(by_id(records, "malaria_follow_up"), TODAY) == "past_review_date"
    assert servability(by_id(records, "cholera_immediate_action"), TODAY) is None


def test_not_yet_effective(records):
    assert servability(by_id(records, "cholera_immediate_action"), date(2026, 1, 1)) == "not_yet_effective"


def test_language_filter_uses_fallback(records):
    allowed = filter_records(records, AccessContext(("CHP",), "sw", TODAY, fallback_languages=("en",))).allowed
    assert {r.language for r in allowed} == {"sw", "en"}
    sw_only = filter_records(records, AccessContext(("CHP",), "sw", TODAY, fallback_languages=())).allowed
    assert {r.language for r in sw_only} == {"sw"}


def test_location_restriction(records):
    rec = by_id(records, "cholera_referral").model_copy(update={"location_applicability": ["Turkana"]})
    assert permission(rec, AccessContext(("CHP",), "en", TODAY)) == "location"
    assert permission(rec, AccessContext(("CHP",), "en", TODAY, location="turkana")) is None


def test_active_record_requires_approval(records):
    data = by_id(records, "cholera_referral").model_dump() | {"approved_by": None}
    with pytest.raises(ValueError, match="requires approved_by"):
        ProtocolRecord.model_validate(data)


def test_two_active_versions_rejected(records):
    rec = by_id(records, "cholera_referral")
    with pytest.raises(CorpusError, match="more than one active"):
        validate_corpus([rec, rec.model_copy(update={"source_version": "2026-09"})])
