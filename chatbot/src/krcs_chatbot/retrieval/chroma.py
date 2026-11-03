"""Chroma hybrid retriever (AI/ML spec 7.8): dense embeddings in Chroma + in-process BM25, fused with RRF.

Chroma's local mode stores dense vectors only, so the lexical half reuses LexicalRetriever. Both halves are
searched only within the record keys allowed by access.filter_records (a Chroma `where` filter for the dense
half), so access rules live in one place rather than being re-encoded here.

Raw cosine similarity is not comparable across models (multilingual-e5 rarely scores below 0.7, Qwen3 often
does), and the confidence gate needs a [0, 1] relevance. Each index therefore calibrates its own model:
  floor   = highest similarity any off-topic probe reaches against the corpus (what "unrelated" looks like)
  ceiling = median similarity of each record's own situation text to that record (what "on target" looks like)
and maps cosine linearly from [floor, ceiling] onto [0, 1]. A reranker, when configured, replaces this score.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass

from ..models import ProtocolRecord
from .base import Candidate
from .lexical import LexicalRetriever
from .models import Embedder

RRF_K = 60

# Questions a field user might send that no response protocol answers, in English and Kiswahili.
# Keep these distinct from the evaluation sets' off-topic items, or calibration is tuned on test data.
OFF_TOPIC_PROBES = [
    "when is the next football match",
    "how do I reset my phone password",
    "where can I buy airtime",
    "what is the weather forecast for tomorrow",
    "how much does a bus ticket to Nairobi cost",
    "mechi ya mpira ni lini",
    "nawezaje kubadilisha nenosiri la simu yangu",
    "ninunue wapi vocha ya simu",
    "hali ya hewa kesho itakuwaje",
    "nauli ya basi kwenda Nairobi ni pesa ngapi",
]


@dataclass(frozen=True)
class Calibration:
    floor: float
    ceiling: float

    def __call__(self, cosine: float) -> float:
        span = max(self.ceiling - self.floor, 1e-6)
        return max(0.0, min(1.0, (cosine - self.floor) / span))


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def calibrate(
    embedder: Embedder, records: Sequence[ProtocolRecord], doc_vecs: Sequence[Sequence[float]]
) -> Calibration:
    floor = max(max(_dot(q, d) for d in doc_vecs) for q in embedder.embed_queries(OFF_TOPIC_PROBES))
    own = [_dot(q, d) for q, d in zip(embedder.embed_queries([r.situation for r in records]), doc_vecs, strict=True)]
    ceiling = statistics.median(own)
    if ceiling <= floor:  # degenerate model or corpus; fall back to raw cosine
        return Calibration(0.0, 1.0)
    return Calibration(floor, ceiling)


def collection_name(name: str) -> str:
    """Chroma names: 3-512 chars of [a-zA-Z0-9._-], starting and ending alphanumeric."""
    name = re.sub(r"[^a-zA-Z0-9._-]+", "-", name).strip("._-")[:512]
    return name if len(name) >= 3 else f"idx-{name}x"


class ChromaHybridRetriever:
    def __init__(
        self, embedder: Embedder, path: str = "", collection: str = "response_protocols", hybrid: bool = True
    ) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        settings = ChromaSettings(anonymized_telemetry=False)
        self.client = chromadb.PersistentClient(path, settings) if path else chromadb.EphemeralClient(settings)
        self.embedder = embedder
        self.collection_name = collection_name(collection)
        self.hybrid = hybrid
        self.lexical = LexicalRetriever()
        self.calibration = Calibration(0.0, 1.0)
        self._records: dict[str, ProtocolRecord] = {}
        self._collection = None

    def index(self, records: Sequence[ProtocolRecord], texts: Sequence[str]) -> None:
        self.drop()
        vecs = self.embedder.embed_documents(texts)
        self._collection = self.client.create_collection(
            self.collection_name, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )
        self._collection.add(
            ids=[r.key for r in records],
            embeddings=vecs,
            metadatas=[
                {"key": r.key, "protocol_id": r.protocol_id, "language": r.language, "source_version": r.source_version}
                for r in records
            ],
        )
        self.lexical.index(records, texts)
        self.calibration = calibrate(self.embedder, records, vecs)
        self._records = {r.key: r for r in records}

    def _dense(self, query: str, allowed_keys: set[str], k: int) -> dict[str, float]:
        """key -> cosine similarity for the top-k allowed records."""
        n = min(k, len(allowed_keys))
        res = self._collection.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=n,
            where={"key": {"$in": sorted(allowed_keys)}},
            include=["distances"],
        )
        return {key: 1.0 - dist for key, dist in zip(res["ids"][0], res["distances"][0], strict=True)}

    def search(self, query: str, allowed_keys: set[str], k: int) -> list[Candidate]:
        if not allowed_keys or self._collection is None:
            return []
        dense = self._dense(query, allowed_keys, k)
        lexical = (
            {c.record.key: c.model_score for c in self.lexical.search(query, allowed_keys, k)} if self.hybrid else {}
        )

        # Reciprocal rank fusion decides which records are candidates and in what order.
        rrf: dict[str, float] = {}
        for ranked in (sorted(dense, key=dense.get, reverse=True), [kk for kk in lexical if lexical[kk] > 0]):
            for rank, key in enumerate(ranked, start=1):
                rrf[key] = rrf.get(key, 0.0) + 1.0 / (RRF_K + rank)

        out = []
        for key in sorted(rrf, key=rrf.get, reverse=True)[:k]:
            record = self._records.get(key)
            if record is None or key not in allowed_keys:
                continue  # defence in depth: never trust the index alone for access control
            # Relevance for the gate: the stronger of the two calibrated signals.
            score = max(self.calibration(dense[key]) if key in dense else 0.0, lexical.get(key, 0.0))
            out.append(Candidate(record, score))
        out.sort(key=lambda c: c.model_score, reverse=True)
        return out

    def drop(self) -> None:
        """Delete this retriever's collection once a newer corpus version has replaced it."""
        with suppress(Exception):
            self.client.delete_collection(self.collection_name)
        self._collection = None
