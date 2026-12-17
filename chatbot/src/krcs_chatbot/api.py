"""HTTP API for the retrieval service (workplan section 9).

Run: uvicorn krcs_chatbot.api:app --port 8100

This service is internal: only Frappe calls it, presenting KRCS_SERVICE_TOKEN as a bearer
token. Frappe resolves who the user is and passes their Frappe roles, language and region;
the service never infers identity from message text. Frappe stores every result (including
`trace`), creates escalations and owns feedback (docs/frappe_interface.md).
"""

from __future__ import annotations

import asyncio
import hmac
import logging
from contextlib import asynccontextmanager, suppress
from datetime import date

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from . import __version__, safety
from .config import Settings
from .extraction import Extractor, Vocabulary, load_lexicon
from .general_answer import GeneralAnswerer
from .intent import classify_intent
from .language import detect_language
from .llm import ModelEndpoint
from .model_extraction import ModelExtractor
from .models import ICD11Code
from .normalise import AliasData
from .pipeline import ChatRequest, Index, NotReady, ResponseSupportPipeline
from .triage import Triager

log = logging.getLogger("krcs_chatbot")


class IntentIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class IntentOut(BaseModel):
    intent: str
    confidence: float
    signals: list[str]


class RetrieveIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    roles: list[str] = Field(min_length=1)
    language: str | None = None
    location: str | None = None
    k: int = Field(default=5, ge=1, le=20)


class RankedOut(BaseModel):
    protocol_id: str
    language: str
    source_version: str
    title: str
    confidence: float
    model_score: float
    alias_signal: float


class RetrieveOut(BaseModel):
    language: str
    diseases: list[str]
    unsupported_diseases: list[str]
    stages: list[str]
    corpus_version: str
    results: list[RankedOut]


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    roles: list[str] = Field(min_length=1)
    language: str | None = None
    location: str | None = None
    selected_protocol_id: str | None = None
    # A Knowledge Base passage id from an earlier "reference" reply's documents; fetched again with the same access.
    selected_passage_id: str | None = None
    user_ref: str | None = None
    request_id: str | None = None
    # The user's app capabilities (capabilities.get_user_capabilities in Frappe), for report counts and services.
    capabilities: list[str] | None = None


class ProtocolRef(BaseModel):
    protocol_id: str
    language: str
    source_version: str
    title: str
    citation: str
    placeholder: bool
    icd11: list[ICD11Code] = []


class DocumentRef(BaseModel):
    """A Knowledge Base passage (outcome "reference"); the first one is the passage shown."""

    id: str
    doc: str = ""  # the Knowledge Document, which Frappe's Chatbot Query Log links to
    title: str
    version: str
    section: str
    page: int | None
    citation: str
    category: str
    diseases: list[str]
    regions: list[str]
    language: str
    score: float | None
    confidence: str
    review_date: str | None = None
    expiry_date: str | None = None


class ReportQueryOut(BaseModel):
    """For outcome "count": Frappe runs this as the asking user and fills {count} / {rows} in `message`."""

    doctype: str
    filters: list[list]
    group_by: str | None
    date_field: str
    from_date: str | None
    to_date: str | None


class ServiceOut(BaseModel):
    """An app service offered in an "info" reply; `link` is the app URL from Frappe plus the page path."""

    key: str
    label: str
    path: str
    link: str
    description: str


class OptionOut(BaseModel):
    number: int
    protocol_id: str
    title: str


class KnowledgeBaseTrace(BaseModel):
    """What the Knowledge Base returned when it was asked, including passages too weak to show."""

    detected_disease: str | None  # Frappe's canonical key, e.g. "awd-cholera"
    detected_disease_name: str | None = None
    confidence_thresholds: dict
    thresholds_valid: bool = False
    results: list[dict]  # {id, score, confidence} per passage returned, best first
    took_ms: int | None = None  # Frappe's processing time
    elapsed_ms: float | None = None  # the service's wait, network included
    status: int | None = None
    error_kind: str | None = None  # unavailable, timeout, forbidden, not_found, invalid_request, malformed, error


class TraceOut(BaseModel):
    """Decision detail for Frappe's Chatbot Query Log (not shown to users)."""

    corpus_version: str
    # What the message looks like: "en", "sw", "sheng" or "mixed" (the reply is always "en" or "sw").
    language_variety: str = ""
    intent_signals: list[str]
    diseases: list[str]
    unsupported_diseases: list[str]
    stages: list[str]
    top: list[RankedOut]
    knowledge_base_error: str | None = None
    knowledge_base: KnowledgeBaseTrace | None = None


class ChatOut(BaseModel):
    request_id: str
    route: str
    outcome: str
    reason: str
    language: str
    message: str | None
    escalate: bool
    protocol: ProtocolRef | None
    documents: list[DocumentRef] = []
    query: ReportQueryOut | None = None
    services: list[ServiceOut] = []
    options: list[OptionOut]
    confidence: float | None
    latency_ms: float
    trace: TraceOut


class SymptomIn(BaseModel):
    id: str = Field(min_length=1, max_length=140)
    label: str = Field(min_length=1, max_length=140)
    category: str | None = None
    aliases: list[str] = []


class RegionIn(BaseModel):
    id: str = Field(min_length=1, max_length=140)
    label: str = Field(min_length=1, max_length=140)
    aliases: list[str] = []


class SubCountyIn(RegionIn):
    region: str = Field(min_length=1, max_length=140)


class VocabularyIn(BaseModel):
    """The caller's Frappe records, so extraction never keeps its own lists (Frappe is the source of truth)."""

    symptoms: list[SymptomIn] = Field(default=[], max_length=500)
    regions: list[RegionIn] = Field(default=[], max_length=200)
    sub_counties: list[SubCountyIn] = Field(default=[], max_length=2000)


class ExtractIn(BaseModel):
    """A free-text report (AI/ML §3.1). `today` is the reporter's date (Africa/Nairobi), for "yesterday"."""

    text: str = Field(min_length=1, max_length=2000)
    language: str | None = None
    today: date | None = None
    vocabulary: VocabularyIn = VocabularyIn()
    request_id: str | None = None


class ExtractedField(BaseModel):
    value: object
    confidence: float
    autofill: bool  # confidence >= autofill_threshold: fill it in; otherwise ask the reporter
    method: str
    evidence: list[dict]  # {text, start, end}: the words in `text` the value came from
    items: list[dict] = []  # symptoms: one entry per symptom found


class ExtractOut(BaseModel):
    request_id: str | None
    extractor: str
    language: str
    intent: str
    is_report: bool
    fields: dict[str, ExtractedField]
    mentioned_diseases: list[dict]
    danger_signs: list[str]
    threat: str  # routine | elevated | high
    negated: list[str]
    notes: list[str]
    confidence: float
    missing: list[str]
    autofill_threshold: float
    latency_ms: float
    # safety.py's reason when the text is refused or needs a referral. blocked_instruction: nothing is extracted.
    safety: str | None = None


class TriageIn(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    roles: list[str] = []  # the asker's Frappe roles; [] = a community member
    request_id: str | None = None


class TriageOut(BaseModel):
    request_id: str | None
    decision: str  # urgent | refer | answer
    kind: str  # for urgent: danger_sign | self_harm | violence
    topic: str
    language: str
    search_terms: str
    search_query: str  # the text to search the Knowledge Base with
    reasons: list[str]
    source: str  # rules | rules+model
    model: str
    latency_ms: float


class GeneralAnswerIn(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    language: str = "en"  # from /triage
    request_id: str | None = None


class GeneralAnswerOut(BaseModel):
    request_id: str | None
    ok: bool  # false: send nothing, hand the question to a person
    text: str  # the answer with its label, when ok
    reason: str
    language: str
    model: str
    latency_ms: float
    flags: list[str]


class CorpusStatus(BaseModel):
    status: str
    source: str
    corpus_version: str | None = None
    records: int = 0
    loaded_at: str | None = None
    diseases: list[str] = []
    # Which retrieval tier and models are serving, e.g. "chroma: Qwen/Qwen3-Embedding-0.6B + Qwen/Qwen3-Reranker-0.6B".
    retriever: str = ""


def _ranked_out(s) -> RankedOut:
    return RankedOut(
        protocol_id=s.protocol_id,
        language=s.record.language,
        source_version=s.record.source_version,
        title=s.record.title,
        confidence=round(s.confidence, 4),
        model_score=round(s.model_score, 4),
        alias_signal=round(s.alias_signal, 4),
    )


def _kb_trace(kb) -> KnowledgeBaseTrace:
    return KnowledgeBaseTrace(
        detected_disease=kb.detected_disease,
        detected_disease_name=kb.detected_disease_name,
        confidence_thresholds=kb.confidence_thresholds,
        thresholds_valid=kb.thresholds_valid,
        results=[{"id": h.id, "score": h.score, "confidence": h.confidence} for h in kb.returned],
        took_ms=kb.took_ms,
        elapsed_ms=kb.elapsed_ms,
        status=kb.status,
        error_kind=kb.error_kind,
    )


def _status(p: ResponseSupportPipeline) -> CorpusStatus:
    source = p.source.name if p.source else "memory"
    if not p.ready:
        return CorpusStatus(status="not_ready", source=source, retriever=p.describe_models())
    idx: Index = p.index
    return CorpusStatus(
        status="ready",
        source=source,
        corpus_version=idx.version,
        records=len(idx.records),
        loaded_at=idx.loaded_at.isoformat(),
        diseases=sorted(idx.aliases.disease_aliases),
        retriever=p.describe_models(),
    )


async def _refresh_loop(p: ResponseSupportPipeline, seconds: int) -> None:
    while True:
        await asyncio.sleep(seconds if p.ready else min(seconds, 15))
        try:
            await run_in_threadpool(p.reload)
        except Exception as exc:  # keep serving the last good corpus
            log.warning("corpus refresh failed: %s", exc)


def token_check(settings: Settings):
    """The bearer-token dependency: KRCS_SERVICE_TOKEN, or no check when it is unset (development only)."""
    bearer = HTTPBearer(auto_error=False)

    def authorised(creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> None:
        if not settings.service_token:
            return
        if creds is None or not hmac.compare_digest(creds.credentials, settings.service_token):
            raise HTTPException(401, "invalid service token")

    return authorised


def create_app(
    pipeline: ResponseSupportPipeline | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    settings = settings or (pipeline.settings if pipeline else Settings.from_env())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        p = app.state.pipeline
        if p is None:
            p = app.state.pipeline = ResponseSupportPipeline.from_settings(settings)
        if not p.ready and p.source is not None:
            try:
                await run_in_threadpool(p.reload)
            except Exception as exc:
                log.warning("initial corpus load failed, will retry: %s", exc)
        if not settings.service_token:
            log.warning("KRCS_SERVICE_TOKEN is not set: the API is unauthenticated (development only)")
        task = None
        if p.source is not None and settings.refresh_seconds > 0:
            task = asyncio.create_task(_refresh_loop(p, settings.refresh_seconds))
        yield
        if task:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app = FastAPI(title="KRCS Response Support Retrieval Service", version=__version__, lifespan=lifespan)
    app.state.pipeline = pipeline
    lexicon = load_lexicon(settings.lexicon_path)
    file_aliases = AliasData.load(settings.aliases_path)
    model_client = httpx.Client() if settings.extraction_model_url else None
    authorised = token_check(settings)
    general = (
        ModelEndpoint(
            settings.general_model_url,
            settings.general_model,
            settings.general_model_api,
            settings.general_model_timeout,
            settings.general_model_key,
        )
        if settings.general_model_url
        else None
    )
    triager = Triager(general)
    answerer = GeneralAnswerer(general) if general else None

    def get_pipeline(request: Request) -> ResponseSupportPipeline:
        p = request.app.state.pipeline
        if p is None or not p.ready:
            raise HTTPException(503, "corpus not loaded")
        return p

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready", response_model=CorpusStatus)
    def ready(request: Request) -> CorpusStatus:
        p = request.app.state.pipeline
        status = _status(p) if p else CorpusStatus(status="not_ready", source="none")
        if status.status != "ready":
            raise HTTPException(503, status.model_dump())
        return status

    @app.post("/admin/reload", response_model=CorpusStatus, dependencies=[Depends(authorised)])
    async def reload(request: Request) -> CorpusStatus:
        """Called by Frappe after an Active protocol or a synonym term changes."""
        p = request.app.state.pipeline
        try:
            await run_in_threadpool(p.reload)
        except NotReady as exc:
            raise HTTPException(409, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(502, f"corpus reload failed: {exc}") from exc
        return _status(p)

    @app.post("/classify-intent", response_model=IntentOut, dependencies=[Depends(authorised)])
    def classify(body: IntentIn) -> IntentOut:
        r = classify_intent(body.text)
        return IntentOut(intent=r.intent, confidence=r.confidence, signals=r.signals)

    @app.post("/retrieve-protocol", response_model=RetrieveOut, dependencies=[Depends(authorised)])
    def retrieve(body: RetrieveIn, p: ResponseSupportPipeline = Depends(get_pipeline)) -> RetrieveOut:
        idx = p.index
        language = body.language or detect_language(body.query)
        analysis, _, ranked = p.retrieve(body.query, body.roles, language, body.location, idx)
        return RetrieveOut(
            language=language,
            diseases=analysis.diseases,
            unsupported_diseases=analysis.unsupported_diseases,
            stages=[s.value for s in analysis.stages],
            corpus_version=idx.version,
            results=[_ranked_out(s) for s in ranked[: body.k]],
        )

    @app.post("/extract", response_model=ExtractOut, dependencies=[Depends(authorised)])
    def extract(body: ExtractIn, request: Request) -> ExtractOut:
        """Free-text report -> Case Report fields with confidence and evidence. Works without the corpus;
        disease names come from Frappe's synonyms when the corpus is loaded."""
        p = request.app.state.pipeline
        aliases = p.index.aliases if p is not None and p.ready else file_aliases
        vocab = Vocabulary(**body.vocabulary.model_dump())
        extractor = Extractor(lexicon, aliases)
        if settings.extraction_model_url:
            extractor = ModelExtractor(
                extractor,
                settings.extraction_model_url,
                settings.extraction_model,
                settings.extraction_model_timeout,
                settings.extraction_model_key,
                model_client,
                settings.extraction_model_api,
            )
        r = extractor.extract(body.text, vocab, body.today or date.today(), body.language)
        log.info("extract %s", {"request_id": body.request_id, "fields": sorted(r.fields), "threat": r.threat})
        out = r.to_dict()
        # Extraction has no roles: a reporter here is treated as the public.
        reason = safety.check(body.text, ["Guest"], bool(r.mentioned_diseases))
        if reason == safety.BLOCKED_INSTRUCTION:
            out.update(is_report=False, fields={}, mentioned_diseases=[], danger_signs=[], threat="routine")
        return ExtractOut(request_id=body.request_id, safety=reason, **out)

    @app.post("/triage", response_model=TriageOut, dependencies=[Depends(authorised)])
    def triage(body: TriageIn) -> TriageOut:
        """What to do with a question before the Knowledge Base: urgent, refer or answer (triage.py)."""
        t = triager.triage(body.text, body.roles)
        log.info("triage %s", {"request_id": body.request_id, "decision": t.decision, "kind": t.kind})
        out = t.to_dict()
        return TriageOut(request_id=body.request_id, search_query=t.search_query(body.text), **out)

    @app.post("/general-answer", response_model=GeneralAnswerOut, dependencies=[Depends(authorised)])
    def general_answer(body: GeneralAnswerIn) -> GeneralAnswerOut:
        """A labelled general answer, for a question /triage marked "answer" that the Knowledge Base could not
        answer (general_answer.py). Re-triages first: a caller that skipped /triage cannot get an urgent question
        answered."""
        if answerer is None:
            raise HTTPException(503, "no general model configured (KRCS_GENERAL_MODEL_URL)")
        t = triager.rules(body.text)
        if t.reasons != ["rules:no_model"]:  # urgent words, or a safety refusal (medicines, diagnosis, tricks)
            return GeneralAnswerOut(request_id=body.request_id, ok=False, text="", reason=t.reasons[0],
                                    language=body.language, model="", latency_ms=0.0, flags=[])  # fmt: skip
        a = answerer.answer(body.text, body.language)
        log.info("general-answer %s", {"request_id": body.request_id, "ok": a.ok, "reason": a.reason})
        return GeneralAnswerOut(request_id=body.request_id, **a.to_dict())

    @app.post("/chat", response_model=ChatOut, dependencies=[Depends(authorised)])
    def chat(body: ChatIn, p: ResponseSupportPipeline = Depends(get_pipeline)) -> ChatOut:
        r = p.chat(ChatRequest(**body.model_dump()))
        a = r.analysis
        return ChatOut(
            request_id=r.request_id,
            route=r.route,
            outcome=r.outcome,
            reason=r.reason,
            language=r.language,
            message=r.message,
            escalate=r.outcome == "escalate",
            protocol=ProtocolRef(
                protocol_id=r.protocol.protocol_id,
                language=r.protocol.language,
                source_version=r.protocol.source_version,
                title=r.protocol.title,
                citation=r.protocol.citation,
                placeholder=r.protocol.placeholder,
                icd11=r.protocol.icd11,
            )
            if r.protocol
            else None,
            documents=[
                DocumentRef(
                    id=d.id,
                    doc=d.document,
                    title=d.title,
                    version=d.version,
                    section=d.section,
                    page=d.page,
                    citation=d.citation,
                    category=d.category,
                    diseases=list(d.diseases),
                    regions=list(d.regions),
                    language=d.language,
                    score=d.score,
                    confidence=d.confidence,
                    review_date=d.review_date or None,
                    expiry_date=d.expiry_date or None,
                )
                for d in r.documents
            ],
            query=ReportQueryOut(**r.report_query.to_dict()) if r.report_query else None,
            services=[
                ServiceOut(
                    key=s.key,
                    label=s.label,
                    path=s.path,
                    link=f"{r.app_url}{s.path}",
                    description=s.describe(r.language),
                )
                for s in r.services
            ],
            options=[
                OptionOut(number=i, protocol_id=o.protocol_id, title=o.record.title) for i, o in enumerate(r.options, 1)
            ],
            confidence=round(r.confidence, 4) if r.confidence is not None else None,
            latency_ms=round(r.latency_ms, 2),
            trace=TraceOut(
                corpus_version=r.corpus_version,
                language_variety=r.language_variety,
                intent_signals=r.intent.signals if r.intent else [],
                diseases=a.diseases if a else [],
                unsupported_diseases=a.unsupported_diseases if a else [],
                stages=[s.value for s in a.stages] if a else [],
                top=[_ranked_out(s) for s in r.ranked[:5]],
                knowledge_base_error=r.knowledge_base_error,
                knowledge_base=_kb_trace(r.knowledge_base) if r.knowledge_base else None,
            ),
        )

    return app


app = create_app()
