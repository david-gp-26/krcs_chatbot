"""Where the corpus comes from.

Frappe (the KRCS `surveillance` app) is the system of record: in production the service pulls
Active protocols, alias terms and chatbot settings from a whitelisted method
(`KRCS_FRAPPE_CORPUS_METHOD`; payload in docs/frappe_interface.md §2). The file source exists
for offline development and tests only.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import httpx

from .app_services import AppData
from .corpus import validate_corpus
from .knowledge_base import DEFAULT_VOCABULARY_METHOD, vocabulary_aliases
from .models import ProtocolRecord
from .normalise import AliasData

DEFAULT_CORPUS_METHOD = "surveillance.chatbot.api.get_retrieval_corpus"


@dataclass
class CorpusBundle:
    records: list[ProtocolRecord]
    aliases: AliasData
    # Values Frappe controls at runtime (currently: escalation_contact).
    overrides: dict = field(default_factory=dict)
    version: str = ""
    # The app's service directory and places (payload `app`); None = use the bundled data/app_reference.json.
    app: AppData | None = None
    loaded_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class CorpusSource(Protocol):
    name: str

    def load(self) -> CorpusBundle: ...


def bundle_from_payload(payload: dict) -> CorpusBundle:
    """Parse the corpus payload format shared by Frappe and the sample data files."""
    records = [ProtocolRecord.model_validate(item) for item in payload["protocols"]]
    validate_corpus(records)
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:12]
    return CorpusBundle(
        records=records,
        aliases=AliasData.from_dict(payload["aliases"]),
        overrides=payload.get("settings") or {},
        version=digest,
        app=AppData.from_dict(payload["app"]) if payload.get("app") else None,
    )


class FileCorpusSource:
    name = "file"

    def __init__(self, corpus_path: Path, aliases_path: Path) -> None:
        self.corpus_path = Path(corpus_path)
        self.aliases_path = Path(aliases_path)

    def load(self) -> CorpusBundle:
        corpus = json.loads(self.corpus_path.read_text(encoding="utf-8"))
        aliases = json.loads(self.aliases_path.read_text(encoding="utf-8"))
        return bundle_from_payload({"protocols": corpus["protocols"], "aliases": aliases})


class FrappeCorpusSource:
    """Pulls the corpus with the API key/secret of a Frappe service user that can only read it."""

    name = "frappe"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        api_secret: str,
        timeout: float = 15.0,
        transport: httpx.BaseTransport | None = None,
        method: str = DEFAULT_CORPUS_METHOD,
    ) -> None:
        if not (base_url and api_key and api_secret):
            raise ValueError(
                "Frappe corpus source needs KRCS_FRAPPE_URL, KRCS_FRAPPE_API_KEY and KRCS_FRAPPE_API_SECRET"
            )
        self.client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"token {api_key}:{api_secret}", "Accept": "application/json"},
            timeout=timeout,
            transport=transport,
        )
        self.method = method

    def load(self) -> CorpusBundle:
        response = self.client.get(f"/api/method/{self.method}")
        response.raise_for_status()
        return bundle_from_payload(response.json()["message"])


class KnowledgeBaseVocabularySource(FrappeCorpusSource):
    """For running on the Frappe Knowledge Base alone, before Response Protocol Reference exists: no protocols,
    and the disease names and synonyms come from Frappe's get_disease_vocabulary (Alert Threshold Config), so
    disease matching uses the same list as Frappe's own detection. Only the stage phrases ("what should I do",
    "nifanye nini"), which are not disease data, come from the local aliases file."""

    name = "knowledge_base"

    def __init__(self, base_url: str, api_key: str, api_secret: str, stage_keywords_path: Path, **kwargs) -> None:
        kwargs.setdefault("method", DEFAULT_VOCABULARY_METHOD)
        super().__init__(base_url, api_key, api_secret, **kwargs)
        self.stage_keywords_path = Path(stage_keywords_path)

    def load(self) -> CorpusBundle:
        response = self.client.get(f"/api/method/{self.method}")
        response.raise_for_status()
        stages = json.loads(self.stage_keywords_path.read_text(encoding="utf-8"))["stage_keywords"]
        aliases = {"diseases": vocabulary_aliases(response.json().get("message")), "stage_keywords": stages}
        return bundle_from_payload({"protocols": [], "aliases": aliases})
