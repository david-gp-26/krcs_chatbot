"""Service settings. Every field can be overridden with a KRCS_<FIELD_NAME> environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"


@dataclass
class Settings:
    # Corpus source: "frappe" (production; Frappe is the system of record), "knowledge_base" (Frappe's Knowledge
    # Base only, no protocols: disease vocabulary from get_disease_vocabulary) or "file" (offline dev/tests).
    source: str = "file"
    frappe_url: str = ""
    frappe_api_key: str = ""
    frappe_api_secret: str = ""
    # Whitelisted Frappe method that returns the corpus payload (docs/frappe_interface.md §2).
    frappe_corpus_method: str = "surveillance.chatbot.api.get_retrieval_corpus"
    # Safety-net pull interval; Frappe also calls POST /admin/reload whenever a protocol changes. 0 = off.
    refresh_seconds: int = 300
    # Frappe Knowledge Base search (docs/frappe_interface.md §2a), consulted when no protocol matches. Uses the
    # same Frappe URL and API key. Empty method = off (with source "knowledge_base" it defaults to Frappe's search).
    knowledge_base_method: str = ""
    knowledge_base_passage_method: str = "surveillance.knowledge_base.get_passage"
    knowledge_base_vocabulary_method: str = "surveillance.knowledge_base.get_disease_vocabulary"
    knowledge_base_limit: int = 5
    # Seconds before a Knowledge Base call is abandoned and the question escalated. The first search after a
    # Frappe restart can take a few seconds while the embedding model loads.
    knowledge_base_timeout: float = 10.0
    # Weakest confidence band shown ("high" or "medium"); weaker passages are escalated. Frappe returns the band
    # per result and calibrates its thresholds on real questions.
    knowledge_base_min_confidence: str = "high"
    # Roles the Knowledge Base accepts as audiences; others are not sent (Frappe answers 417 for an unknown one).
    # Empty = send every role.
    knowledge_base_audiences: tuple[str, ...] = ()
    # Whether users with no role (community / public) may get Knowledge Base passages. Off until KRCS approves
    # public content: "All roles" documents are not necessarily approved for the public (SRS R73, R77).
    knowledge_base_public: bool = False
    # Name the asker (`on_behalf_of` = the request's user_ref) and let Frappe resolve their roles, region and account
    # status itself (Frappe kb-access-2, SRS R62/R63). False = the old contract: send `audience` and `region`.
    knowledge_base_on_behalf_of: bool = True

    corpus_path: Path = DATA_DIR / "response_protocol_reference.json"
    aliases_path: Path = DATA_DIR / "disease_aliases.json"
    # The app's service directory and regions, used when Frappe's corpus payload has no `app` block.
    app_reference_path: Path = DATA_DIR / "app_reference.json"
    # Base URL of the app's pages in reply links, e.g. "https://<site>/surveillance". Empty = the app block's `url`,
    # prefixed with frappe_url when it is a relative path, so links open from WhatsApp.
    app_url: str = ""
    # Everyday English / Kiswahili words per Frappe Symptom, for free-text extraction (POST /extract).
    lexicon_path: Path = DATA_DIR / "symptom_lexicon.json"
    # Model-assisted extraction (model_extraction.py, PLAN 4a): an OpenAI-compatible server (Ollama, vLLM,
    # llama.cpp) e.g. "http://localhost:11434/v1". Empty = rules only. The rules stay the fallback.
    extraction_model_url: str = ""
    extraction_model: str = "gemma3:4b"
    extraction_model_key: str = ""
    # "openai" (/chat/completions: vLLM, llama.cpp) or "ollama" (Ollama's /api/chat with thinking off; the URL is
    # then the server root, e.g. "http://localhost:11434"), or "anthropic" (Claude as a stand-in until the fine-tuned
    # model is hosted: URL https://api.anthropic.com, model e.g. claude-sonnet-5-5, key = Anthropic API key;
    # plain HTTP, nothing extra to install)
    extraction_model_api: str = "openai"
    # Seconds before the model is abandoned and the rules answer alone. Keep it 1-2 s under Frappe's Extraction
    # Timeout (WhatsApp Settings, default 8 s), which is how long Frappe waits for /extract.
    extraction_model_timeout: float = 6.0

    # Question triage and general answers (triage.py, general_answer.py; PLAN Step 7). Frappe's knowledge_base.ask
    # calls them for every channel (docs/frappe_interface.md §3c). Empty URL = rules only: urgent words and safety
    # refusals still work, nothing is marked "answer" and /general-answer returns 503.
    general_model_url: str = ""
    general_model: str = "qwen3:8b"
    general_model_key: str = ""
    # "ollama" (URL = server root), "openai" (URL ends in /v1) or "anthropic" (Claude stand-in, as for extraction)
    general_model_api: str = "ollama"
    # Per call; our own budget, not a limit set by Frappe or WhatsApp (questions are answered in Frappe's background
    # job). Triage and answer are two calls; Claude Sonnet 5.5 measured a median of 3.8 s for both (p95 5.4 s).
    # Change it as needed: a timeout only means the rules decide alone, or the question goes to a person.
    general_model_timeout: float = 4.0

    # Bearer token Frappe must present. The service should only be reachable from Frappe.
    service_token: str = ""
    # Optional local debug log; Frappe's Chatbot Query Log is the system of record. Empty = off.
    audit_log_path: str = ""

    # "lexical" (in-process BM25 baseline), "chroma" (AI/ML spec 7.8: dense in Chroma + BM25, RRF-fused)
    # or "qdrant" (dense + sparse in Qdrant). Model results: docs/model_benchmark.md.
    retriever: str = "lexical"
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    # Empty = no reranking. "Qwen/Qwen3-Reranker-0.6B" or a sentence-transformers cross-encoder name.
    reranker_model: str = ""
    rerank_top_n: int = 5  # reranker cost is linear in this; ~0.6B models on CPU
    # "uncertain": rerank only when retrieval + alias evidence alone would not give a confident answer, so
    # validated confident answers are unchanged and reranker latency is paid only where it can help.
    # "always": rerank every query.
    rerank_when: str = "uncertain"
    model_device: str = "cpu"
    chroma_path: str = ""  # empty = in-memory; the index is rebuilt from Frappe on every load anyway
    chroma_collection: str = "response_protocols"
    qdrant_url: str = ":memory:"
    qdrant_collection: str = "response_protocols"

    # Languages whose content may be served when none exists in the user's language.
    fallback_languages: tuple[str, ...] = ("en",)

    # Confidence = alias_weight * alias_signal + (1 - alias_weight) * model_score.
    # Thresholds are provisional and must be calibrated on the labelled set (Phase 2).
    alias_weight: float = 0.6
    answer_threshold: float = 0.70
    answer_margin: float = 0.08
    clarify_floor: float = 0.35
    clarify_window: float = 0.15
    max_clarify_options: int = 4
    retrieval_k: int = 20

    # Used only when the corpus source does not supply one (Frappe sends settings.escalation_contact).
    escalation_contact: str = "[escalation contact to be confirmed]"

    @classmethod
    def from_env(cls) -> Settings:
        overrides = {}
        for f in fields(cls):
            raw = os.environ.get(f"KRCS_{f.name.upper()}")
            if raw is None:
                continue
            default = f.default
            if isinstance(default, Path):
                overrides[f.name] = Path(raw)
            elif isinstance(default, tuple):
                overrides[f.name] = tuple(x.strip() for x in raw.split(",") if x.strip())
            elif isinstance(default, bool):
                overrides[f.name] = raw.lower() in {"1", "true", "yes"}
            elif isinstance(default, int):
                overrides[f.name] = int(raw)
            elif isinstance(default, float):
                overrides[f.name] = float(raw)
            else:
                overrides[f.name] = raw
        return cls(**overrides)
