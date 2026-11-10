"""Protocol Query Flow (workplan section 4):

normalise -> role/language filter -> retrieval -> rerank -> confidence gate -> deterministic render

The corpus is loaded from a CorpusSource (Frappe in production) into an immutable Index.
Reloads build a new Index and swap it in atomically, so requests in flight are unaffected.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from pathlib import Path

from . import safety
from .access import AccessContext, AccessDecision, filter_records
from .app_services import AppData, ServiceEntry
from .audit import AuditLog
from .config import Settings
from .corpus import rerank_text, search_text
from .gate import GateDecision, Outcome, ScoredProtocol, decide, score_candidates
from .intent import Intent, IntentResult, classify_intent
from .knowledge_base import DEFAULT_KNOWLEDGE_BASE_METHOD, KnowledgeBaseClient, KnowledgeBaseHit, KnowledgeBaseResult
from .language import classify_language
from .models import ProtocolRecord
from .normalise import AliasData, QueryAnalysis
from .renderer import (
    render_answer,
    render_blocked,
    render_clarify,
    render_clinical_referral,
    render_escalate,
    render_greeting,
    render_reference,
    render_service,
    render_service_denied,
    render_services,
    render_unavailable,
)
from .reports import (
    REQUIRED_CAPABILITY,
    ReportQuery,
    parse_report_query,
    render_report_count,
    render_report_denied,
    render_unknown_disease,
)
from .retrieval.base import Retriever
from .retrieval.lexical import LexicalRetriever
from .retrieval.models import NoopReranker, Reranker
from .sources import CorpusBundle, CorpusSource, FileCorpusSource, FrappeCorpusSource, KnowledgeBaseVocabularySource


class NotReady(RuntimeError):
    """No corpus has been loaded yet (e.g. Frappe unreachable at startup)."""


@dataclass
class ChatRequest:
    message: str
    roles: Sequence[str]
    language: str | None = None
    location: str | None = None
    # Set when the user picks an option from a clarification question.
    selected_protocol_id: str | None = None
    # Set when the user asks for a Knowledge Base passage by the stable id a "reference" reply listed. It is
    # fetched again from Frappe with the same audience and region, never served from an earlier reply.
    selected_passage_id: str | None = None
    user_ref: str | None = None
    request_id: str | None = None
    # The user's app capabilities (e.g. "view_reports"), from Frappe. None = not sent: only services that need
    # no capability are offered, and report counts are left to Frappe's permission check.
    capabilities: Sequence[str] | None = None


@dataclass
class ChatResult:
    request_id: str
    route: Intent
    outcome: str  # Outcome value, or "routed" / "greeting" / "count" / "info"
    reason: str
    language: str
    message: str | None
    protocol: ProtocolRecord | None = None
    options: list[ScoredProtocol] = field(default_factory=list)
    ranked: list[ScoredProtocol] = field(default_factory=list)
    intent: IntentResult | None = None
    analysis: QueryAnalysis | None = None
    # Knowledge Base passages returned for a "reference" outcome, best first; hits[0] is the one shown.
    documents: list[KnowledgeBaseHit] = field(default_factory=list)
    knowledge_base_error: str | None = None
    # The Knowledge Base response when it was asked (shown or not), for the trace.
    knowledge_base: KnowledgeBaseResult | None = None
    # For a "count" outcome: the Case Report query Frappe runs as the user to fill {count} / {rows} in message.
    report_query: ReportQuery | None = None
    # App services offered in an "info" reply (the directory, or the one service asked about).
    services: list[ServiceEntry] = field(default_factory=list)
    app_url: str = ""  # base of the service links, from the same corpus as the reply
    corpus_version: str = ""
    latency_ms: float = 0.0
    # What the message itself looks like ("en", "sw", "sheng", "mixed"), whatever language the reply is in.
    language_variety: str = ""

    @property
    def confidence(self) -> float | None:
        return self.ranked[0].confidence if self.ranked else None


@dataclass(frozen=True)
class Index:
    records: list[ProtocolRecord]
    aliases: AliasData
    texts: dict[str, str]
    rerank_texts: dict[str, str]
    retriever: Retriever
    version: str
    loaded_at: datetime
    escalation_contact: str
    app: AppData


class ResponseSupportPipeline:
    def __init__(
        self,
        settings: Settings,
        retriever_factory: Callable[[str], Retriever] | None = None,
        reranker: Reranker | None = None,
        audit: AuditLog | None = None,
        clock: Callable[[], date] = date.today,
        source: CorpusSource | None = None,
        knowledge_base: KnowledgeBaseClient | None = None,
    ) -> None:
        self.settings = settings
        self.retriever_factory = retriever_factory or (lambda version: LexicalRetriever())
        self.reranker = reranker or NoopReranker()
        self.audit = audit or AuditLog(None)
        self.clock = clock
        self.source = source
        self.knowledge_base = knowledge_base
        self._index: Index | None = None
        self._reload_lock = threading.Lock()
        self._default_app: AppData | None = None

    @classmethod
    def from_records(
        cls, records: list[ProtocolRecord], aliases: AliasData, settings: Settings, **kwargs
    ) -> ResponseSupportPipeline:
        """Build a ready pipeline from in-memory data (tests, evaluation)."""
        pipeline = cls(settings, **kwargs)
        pipeline.load(CorpusBundle(records, aliases, version="local"))
        return pipeline

    @classmethod
    def from_settings(cls, settings: Settings) -> ResponseSupportPipeline:
        """Build an (empty) pipeline wired to the configured source. Call reload() to load the corpus."""
        if settings.source == "frappe":
            source: CorpusSource = FrappeCorpusSource(
                settings.frappe_url,
                settings.frappe_api_key,
                settings.frappe_api_secret,
                method=settings.frappe_corpus_method,
            )
        elif settings.source == "knowledge_base":
            source = KnowledgeBaseVocabularySource(
                settings.frappe_url,
                settings.frappe_api_key,
                settings.frappe_api_secret,
                stage_keywords_path=settings.aliases_path,
                method=settings.knowledge_base_vocabulary_method,
            )
        else:
            source = FileCorpusSource(settings.corpus_path, settings.aliases_path)

        retriever_factory = None
        if settings.retriever in ("chroma", "qdrant"):
            from .retrieval.models import SentenceTransformerEmbedder

            embedder = SentenceTransformerEmbedder(settings.embedding_model, settings.model_device)
            if settings.retriever == "chroma":
                from .retrieval.chroma import ChromaHybridRetriever

                retriever_factory = lambda version: ChromaHybridRetriever(
                    embedder, settings.chroma_path, f"{settings.chroma_collection}_{version}"
                )
            else:
                from .retrieval.qdrant import QdrantHybridRetriever

                retriever_factory = lambda version: QdrantHybridRetriever(
                    embedder, settings.qdrant_url, f"{settings.qdrant_collection}_{version}"
                )
        elif settings.retriever != "lexical":
            raise ValueError(f"unknown retriever {settings.retriever!r}")
        reranker = None
        if settings.reranker_model:
            from .retrieval.models import make_reranker

            reranker = make_reranker(settings.reranker_model, settings.model_device, settings.rerank_top_n)
        audit = AuditLog(Path(settings.audit_log_path) if settings.audit_log_path else None)
        knowledge_base = None
        kb_method = settings.knowledge_base_method or (
            DEFAULT_KNOWLEDGE_BASE_METHOD if settings.source == "knowledge_base" else ""
        )
        if kb_method:
            knowledge_base = KnowledgeBaseClient(
                settings.frappe_url,
                settings.frappe_api_key,
                settings.frappe_api_secret,
                timeout=settings.knowledge_base_timeout,
                method=kb_method,
                min_confidence=settings.knowledge_base_min_confidence,
                audiences=settings.knowledge_base_audiences,
                passage_method=settings.knowledge_base_passage_method,
                on_behalf_of=settings.knowledge_base_on_behalf_of,
            )
        return cls(settings, retriever_factory, reranker, audit, source=source, knowledge_base=knowledge_base)

    def reload(self) -> Index:
        if self.source is None:
            raise NotReady("no corpus source configured")
        return self.load(self.source.load())

    def load(self, bundle: CorpusBundle) -> Index:
        with self._reload_lock:
            if self._index is not None and self._index.version == bundle.version:
                return self._index
            texts = {r.key: search_text(r, bundle.aliases) for r in bundle.records}
            retriever = self.retriever_factory(bundle.version)
            retriever.index(bundle.records, [texts[r.key] for r in bundle.records])
            previous = self._index
            self._index = Index(
                records=bundle.records,
                aliases=bundle.aliases,
                texts=texts,
                rerank_texts={r.key: rerank_text(r) for r in bundle.records},
                retriever=retriever,
                version=bundle.version,
                loaded_at=bundle.loaded_at,
                escalation_contact=bundle.overrides.get("escalation_contact") or self.settings.escalation_contact,
                app=(bundle.app or self.default_app()).with_base(self.settings.app_url, self.settings.frappe_url),
            )
            if previous is not None and hasattr(previous.retriever, "drop"):
                previous.retriever.drop()  # e.g. delete the superseded Chroma/Qdrant collection
            self.audit.write("corpus_loaded", version=bundle.version, records=len(bundle.records))
            return self._index

    def default_app(self) -> AppData:
        """The bundled service directory, for corpus payloads without an `app` block."""
        if self._default_app is None:
            path = self.settings.app_reference_path
            self._default_app = AppData.load(path) if path and Path(path).exists() else AppData()
        return self._default_app

    @property
    def index(self) -> Index:
        if self._index is None:
            raise NotReady("corpus not loaded")
        return self._index

    @property
    def ready(self) -> bool:
        return self._index is not None

    def describe_models(self) -> str:
        s = self.settings
        if s.retriever == "lexical":
            text = "lexical (BM25)" + (f" + {s.reranker_model}" if s.reranker_model else "")
        else:
            text = f"{s.retriever}: {s.embedding_model}" + (f" + {s.reranker_model}" if s.reranker_model else "")
        return text + (f"; fallback: {self.knowledge_base.method}" if self.knowledge_base else "")

    def access(self, idx: Index, roles: Sequence[str], language: str, location: str | None) -> AccessDecision:
        ctx = AccessContext(tuple(roles), language, self.clock(), location, self.settings.fallback_languages)
        return filter_records(idx.records, ctx)

    def retrieve(
        self, query: str, roles: Sequence[str], language: str, location: str | None = None, idx: Index | None = None
    ) -> tuple[QueryAnalysis, AccessDecision, list[ScoredProtocol]]:
        idx = idx or self.index
        analysis = idx.aliases.analyse(query)
        decision = self.access(idx, roles, language, location)
        expanded = " ".join([query, *analysis.expansion_terms(idx.aliases)])
        candidates = idx.retriever.search(expanded, decision.allowed_keys, self.settings.retrieval_k)
        ranked = score_candidates(candidates, analysis, self.settings, language)
        if not isinstance(self.reranker, NoopReranker):
            before = decide(ranked, self.settings)
            if self.settings.rerank_when == "always" or before.outcome != Outcome.ANSWER:
                candidates = self.reranker.rerank(query, candidates, idx.rerank_texts)
                ranked = score_candidates(candidates, analysis, self.settings, language)
                # The reranker may reorder and choose clarification options, but never create an answer or
                # change which protocol is answered.
                analysis.answer_allowed = (
                    before.outcome == Outcome.ANSWER
                    and bool(ranked)
                    and ranked[0].protocol_id == before.chosen.protocol_id
                )
        ranked = [self._in_language(s, decision, language) for s in ranked]
        return analysis, decision, ranked

    @staticmethod
    def _in_language(s: ScoredProtocol, decision: AccessDecision, language: str) -> ScoredProtocol:
        """Serve the user's-language variant of a protocol whenever the user may receive it."""
        if s.record.language == language:
            return s
        for r in decision.allowed:
            if r.protocol_id == s.protocol_id and r.language == language:
                return replace(s, record=r)
        return s

    def chat(self, req: ChatRequest) -> ChatResult:
        idx = self.index  # one consistent corpus for the whole request
        start = time.perf_counter()
        request_id = req.request_id or uuid.uuid4().hex
        guess = classify_language(req.message)
        language = req.language or guess.language

        if req.selected_protocol_id:
            result = self._select(idx, req, request_id, language)
        elif req.selected_passage_id:
            result = self._select_passage(idx, req, request_id, language)
        else:
            result = self._query(idx, req, request_id, language)

        result.corpus_version = idx.version
        result.language_variety = guess.variety
        result.app_url = idx.app.url
        result.latency_ms = (time.perf_counter() - start) * 1000
        self._log(req, result)
        return result

    def _select(self, idx: Index, req: ChatRequest, request_id: str, language: str) -> ChatResult:
        # Access is re-checked: a selection is just another request and must not bypass filtering.
        allowed = self.access(idx, req.roles, language, req.location).allowed
        variants = [r for r in allowed if r.protocol_id == req.selected_protocol_id]
        if not variants:
            return ChatResult(
                request_id,
                Intent.PROTOCOL_QUERY,
                Outcome.ESCALATE,
                "selection_not_available",
                language,
                render_escalate(language, idx.escalation_contact),
            )
        record = next((r for r in variants if r.language == language), variants[0])
        return ChatResult(
            request_id,
            Intent.PROTOCOL_QUERY,
            Outcome.ANSWER,
            "user_selected",
            language,
            render_answer(record, language),
            protocol=record,
        )

    def _refusal(self, idx: Index, req: ChatRequest, request_id: str, language: str) -> ChatResult | None:
        """Checked before anything is retrieved. Refusals are not escalated: nothing here needs a person's answer."""
        analysis = idx.aliases.analyse(req.message)
        reason = safety.check(req.message, req.roles, bool(analysis.diseases))
        if reason is None:
            return None
        if reason == safety.BLOCKED_INSTRUCTION:
            return ChatResult(
                request_id, Intent.UNKNOWN, "info", reason, language, render_blocked(language), analysis=analysis
            )
        # Someone may well be sick, so the channel also offers a report (route "mixed").
        return ChatResult(
            request_id, Intent.MIXED, "info", reason, language, render_clinical_referral(language), analysis=analysis
        )

    def _query(self, idx: Index, req: ChatRequest, request_id: str, language: str) -> ChatResult:
        refused = self._refusal(idx, req, request_id, language)
        if refused:
            return refused
        intent = classify_intent(req.message)

        if intent.intent == Intent.GREETING:
            return ChatResult(
                request_id,
                intent.intent,
                "greeting",
                "greeting",
                language,
                render_greeting(language, idx.aliases.disease_labels()),
                intent=intent,
            )
        if intent.intent == Intent.REPORT_COUNT:
            return self._report_count(idx, req, request_id, language, intent)
        app_reply = self._app_services(idx, req, request_id, language, intent)
        if app_reply:
            return app_reply
        if intent.intent == Intent.SIGNAL_REPORT:
            # Frappe sends these to the signal-report workflow instead of answering them.
            return ChatResult(request_id, intent.intent, "routed", "signal_report", language, None, intent=intent)

        analysis, _, ranked = self.retrieve(req.message, req.roles, language, req.location, idx)
        route = intent.intent if intent.intent == Intent.MIXED else Intent.PROTOCOL_QUERY

        if analysis.unsupported_diseases and not analysis.diseases:
            gate = GateDecision(Outcome.ESCALATE, "unsupported_disease")
        else:
            gate = decide(ranked, self.settings, allow_answer=analysis.answer_allowed)

        found = None
        if gate.outcome == Outcome.ANSWER:
            message = render_answer(gate.chosen.record, language)
        elif gate.outcome == Outcome.CLARIFY:
            message = render_clarify(gate.options, language)
        else:
            found = self._search_knowledge_base(req, gate, language)
            if found and found.hits and self._on_topic(found, analysis):
                return ChatResult(
                    request_id,
                    route,
                    "reference",
                    "knowledge_base",
                    language,
                    found.public_reply or render_reference(found.hits[0], language),
                    ranked=ranked,
                    intent=intent,
                    analysis=analysis,
                    documents=found.hits,
                    knowledge_base=found,
                )
            message = self._escalation(found, language, idx)

        return ChatResult(
            request_id,
            route,
            gate.outcome,
            gate.reason,
            language,
            message,
            protocol=gate.chosen.record if gate.chosen else None,
            options=gate.options,
            ranked=ranked,
            intent=intent,
            analysis=analysis,
            knowledge_base_error=found.error if found else None,
            knowledge_base=found,
        )

    def _report_count(
        self, idx: Index, req: ChatRequest, request_id: str, language: str, intent: IntentResult
    ) -> ChatResult:
        analysis = idx.aliases.analyse(req.message)

        def info(reason: str, message: str) -> ChatResult:
            return ChatResult(
                request_id, intent.intent, "info", reason, language, message, intent=intent, analysis=analysis
            )

        if req.capabilities is not None and REQUIRED_CAPABILITY not in req.capabilities:
            return info("missing_capability", render_report_denied(language))
        if analysis.unsupported_diseases and not analysis.diseases:
            return info("count_disease_unknown", render_unknown_disease(language, idx.aliases.disease_labels()))
        query = parse_report_query(analysis, idx.app, self.clock(), req.location)
        return ChatResult(
            request_id,
            intent.intent,
            "count",
            "report_count",
            language,
            render_report_count(query, language, idx.aliases),
            intent=intent,
            analysis=analysis,
            report_query=query,
        )

    def _app_services(
        self, idx: Index, req: ChatRequest, request_id: str, language: str, intent: IntentResult
    ) -> ChatResult | None:
        """The service directory, or the one service a navigation question names. Questions naming a disease are
        left to protocol retrieval. None = not a question about the app."""
        service = idx.app.find_service(req.message)
        if not (service or intent.intent == Intent.APP_SERVICES):
            return None
        analysis = idx.aliases.analyse(req.message)
        if analysis.diseases or analysis.unsupported_diseases:
            return None
        route = Intent.APP_SERVICES
        if service is None:
            services = idx.app.available(req.capabilities)
            can_count = req.capabilities is None or REQUIRED_CAPABILITY in req.capabilities
            message = render_services(idx.app, services, language, can_count)
            return ChatResult(
                request_id,
                route,
                "info",
                "service_catalogue",
                language,
                message,
                intent=intent,
                analysis=analysis,
                services=services,
            )
        if not service.allowed(req.capabilities):
            return ChatResult(
                request_id,
                route,
                "info",
                "missing_capability",
                language,
                render_service_denied(service, language),
                intent=intent,
                analysis=analysis,
            )
        return ChatResult(
            request_id,
            route,
            "info",
            "service_info",
            language,
            render_service(idx.app, service, language),
            intent=intent,
            analysis=analysis,
            services=[service],
        )

    def _may_use_knowledge_base(self, roles: Sequence[str]) -> bool:
        """Users with no role (community / public) get no passages unless public passages are allowed."""
        return self.knowledge_base is not None and (
            self.settings.knowledge_base_public or bool([r for r in roles if r and r != "Guest"])
        )

    def _search_knowledge_base(self, req: ChatRequest, gate: GateDecision, language: str) -> KnowledgeBaseResult | None:
        """Ask the Knowledge Base when no protocol matched; never for diseases the corpus marks unsupported.
        None = not asked."""
        if gate.reason != "no_match" or not self._may_use_knowledge_base(req.roles):
            return None
        return self.knowledge_base.search(
            req.message,
            req.roles,
            self.settings.knowledge_base_limit,
            language=language,
            region=req.location,
            user_ref=req.user_ref,
            request_id=req.request_id,
        )

    @staticmethod
    def _on_topic(found: KnowledgeBaseResult, analysis: QueryAnalysis) -> bool:
        """A passage is shown only for a question about a disease or a response step: Frappe detected a disease
        (its vocabulary is authoritative), or the question names one or a stage. Off-topic messages escalate
        even when some passage scores well."""
        return bool(found.detected_disease or analysis.diseases or analysis.stages)

    @staticmethod
    def _escalation(found: KnowledgeBaseResult | None, language: str, idx: Index) -> str:
        if found is not None and found.temporary:
            return render_unavailable(language, idx.escalation_contact)
        return render_escalate(language, idx.escalation_contact)

    def _select_passage(self, idx: Index, req: ChatRequest, request_id: str, language: str) -> ChatResult:
        # Fetched again with the asker's audience and region: an id from an earlier reply grants nothing.
        if not self._may_use_knowledge_base(req.roles):
            return ChatResult(
                request_id,
                Intent.PROTOCOL_QUERY,
                Outcome.ESCALATE,
                "selection_not_available",
                language,
                render_escalate(language, idx.escalation_contact),
            )
        found = self.knowledge_base.get_passage(
            req.selected_passage_id, req.roles, region=req.location, user_ref=req.user_ref, request_id=req.request_id
        )
        if found.hits:
            return ChatResult(
                request_id,
                Intent.PROTOCOL_QUERY,
                "reference",
                "user_selected",
                language,
                render_reference(found.hits[0], language),
                documents=found.hits,
                knowledge_base=found,
            )
        return ChatResult(
            request_id,
            Intent.PROTOCOL_QUERY,
            Outcome.ESCALATE,
            "selection_not_available",
            language,
            self._escalation(found, language, idx),
            knowledge_base_error=found.error,
            knowledge_base=found,
        )

    def _log(self, req: ChatRequest, result: ChatResult) -> None:
        self.audit.write(
            "chat",
            request_id=result.request_id,
            user_ref=req.user_ref,
            roles=list(req.roles),
            language=result.language,
            language_variety=result.language_variety,
            message=req.message,
            selected_protocol_id=req.selected_protocol_id,
            selected_passage_id=req.selected_passage_id,
            outcome=result.outcome,
            reason=result.reason,
            protocol_key=result.protocol.key if result.protocol else None,
            document_key=result.documents[0].key if result.documents else None,
            knowledge_base_returned=[h.key for h in result.knowledge_base.returned] if result.knowledge_base else None,
            knowledge_base_error=result.knowledge_base_error,
            knowledge_base_error_kind=result.knowledge_base.error_kind if result.knowledge_base else None,
            knowledge_base_took_ms=result.knowledge_base.took_ms if result.knowledge_base else None,
            knowledge_base_elapsed_ms=result.knowledge_base.elapsed_ms if result.knowledge_base else None,
            report_query=result.report_query.to_dict() if result.report_query else None,
            corpus_version=result.corpus_version,
            latency_ms=round(result.latency_ms, 2),
        )
