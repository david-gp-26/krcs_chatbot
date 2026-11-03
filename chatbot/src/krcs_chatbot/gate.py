"""Confidence scoring and the answer / clarify / escalate gate (workplan 3.5).

The system never forces a match: anything short of a clear, confident winner becomes
a clarification question or a human escalation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from .config import Settings
from .models import ActionStage, ProtocolRecord
from .normalise import QueryAnalysis, contains_phrase, normalise
from .retrieval.base import Candidate

# Weights inside the alias signal. Disease identity matters more than action stage.
DISEASE_WEIGHT = 0.6
STAGE_WEIGHT = 0.4
# Multiplier when the query names a supported disease and the record is for a different one.
DISEASE_MISMATCH_PENALTY = 0.3


class Outcome(StrEnum):
    ANSWER = "answer"
    CLARIFY = "clarify"
    ESCALATE = "escalate"


@dataclass
class ScoredProtocol:
    record: ProtocolRecord
    confidence: float
    model_score: float
    alias_signal: float
    disease_mismatch: bool

    @property
    def protocol_id(self) -> str:
        return self.record.protocol_id


@dataclass
class GateDecision:
    outcome: Outcome
    reason: str
    chosen: ScoredProtocol | None = None
    options: list[ScoredProtocol] = field(default_factory=list)


def mentions_sign(analysis: QueryAnalysis, record: ProtocolRecord) -> bool:
    return any(contains_phrase(analysis.normalised, normalise(k)) for k in record.symptom_keywords)


def score_candidates(
    candidates: list[Candidate], analysis: QueryAnalysis, settings: Settings, preferred_language: str
) -> list[ScoredProtocol]:
    """Combine retrieval relevance with deterministic alias evidence, one entry per protocol_id."""
    # A message that names neither a disease nor a stage but mentions a record's listed signs ("child has
    # spots and red eyes") is asking what it could be, so the case definition is the implied stage. Without a
    # disease match confidence stays below the answer threshold, so this only orders the clarification
    # options; it can never produce an answer on its own.
    describes_signs = not analysis.diseases and not analysis.stages
    scored: list[ScoredProtocol] = []
    for c in candidates:
        rec = c.record
        disease_hit = rec.disease in analysis.diseases
        mismatch = bool(analysis.diseases) and not disease_hit
        stage_hit = rec.action_stage in analysis.stages or (
            describes_signs and rec.action_stage == ActionStage.CASE_DEFINITION and mentions_sign(analysis, rec)
        )
        alias_signal = DISEASE_WEIGHT * disease_hit + STAGE_WEIGHT * stage_hit
        conf = settings.alias_weight * alias_signal + (1 - settings.alias_weight) * c.model_score
        if mismatch:
            conf *= DISEASE_MISMATCH_PENALTY
        scored.append(ScoredProtocol(rec, conf, c.model_score, alias_signal, mismatch))

    # One entry per protocol. Confidence is the best across language variants (the match is
    # about the protocol, not its translation); the record served is the user's language if present.
    groups: dict[str, list[ScoredProtocol]] = {}
    for s in scored:
        groups.setdefault(s.protocol_id, []).append(s)
    merged = []
    for variants in groups.values():
        best = max(variants, key=lambda s: s.confidence)
        served = next((s for s in variants if s.record.language == preferred_language), best)
        served.confidence = best.confidence
        merged.append(served)
    return sorted(merged, key=lambda s: s.confidence, reverse=True)


def decide(ranked: list[ScoredProtocol], settings: Settings, allow_answer: bool = True) -> GateDecision:
    """allow_answer=False turns a would-be answer into a one-option confirmation ("Did you mean ...?").
    Used when only a reranker made the match confident: reranker probabilities are sharper than the
    retrieval scores the thresholds were set for, and in benchmarking they produced confident wrong answers."""
    if not ranked or ranked[0].confidence < settings.clarify_floor:
        return GateDecision(Outcome.ESCALATE, "no_match")

    top = ranked[0]
    runner_up = ranked[1].confidence if len(ranked) > 1 else 0.0
    if top.confidence >= settings.answer_threshold and top.confidence - runner_up >= settings.answer_margin:
        if allow_answer:
            return GateDecision(Outcome.ANSWER, "confident_match", chosen=top)
        return GateDecision(Outcome.CLARIFY, "confirm_reranked_match", options=[top])

    options = [
        s
        for s in ranked[: settings.max_clarify_options]
        if s.confidence >= settings.clarify_floor and top.confidence - s.confidence <= settings.clarify_window
    ]
    reason = "ambiguous" if len(options) > 1 else "low_confidence"
    return GateDecision(Outcome.CLARIFY, reason, options=options)
