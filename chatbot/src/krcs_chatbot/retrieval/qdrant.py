"""Qdrant hybrid retriever: dense + sparse prefetch fused with RRF (workplan 3.2).

Access filtering uses the record keys allowed by access.filter_records, passed to Qdrant
as a payload filter, so access rules live in one place rather than being re-encoded here.
"""

from __future__ import annotations

import uuid
import zlib
from collections import Counter
from collections.abc import Sequence

from ..models import ProtocolRecord
from ..normalise import tokenize
from .base import Candidate
from .models import Embedder

DENSE = "dense"
SPARSE = "sparse"


def sparse_terms(text: str) -> tuple[list[int], list[float]]:
    """Term-frequency sparse vector over hashed tokens. Qdrant applies IDF server-side."""
    tf = Counter(zlib.crc32(t.encode()) & 0x7FFFFFFF for t in tokenize(text))
    return list(tf.keys()), [float(v) for v in tf.values()]


class QdrantHybridRetriever:
    def __init__(self, embedder: Embedder, url: str = ":memory:", collection: str = "response_protocols") -> None:
        from qdrant_client import QdrantClient

        self.client = QdrantClient(location=url) if url == ":memory:" else QdrantClient(url=url)
        self.embedder = embedder
        self.collection = collection
        self._records: dict[str, ProtocolRecord] = {}

    def index(self, records: Sequence[ProtocolRecord], texts: Sequence[str]) -> None:
        from qdrant_client import models

        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config={DENSE: models.VectorParams(size=self.embedder.dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        self.client.create_payload_index(self.collection, "key", models.PayloadSchemaType.KEYWORD)
        dense = self.embedder.embed_documents(texts)
        points = []
        for record, text, vec in zip(records, texts, dense, strict=True):
            idx, vals = sparse_terms(text)
            points.append(
                models.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, record.key)),
                    vector={DENSE: vec, SPARSE: models.SparseVector(indices=idx, values=vals)},
                    payload={
                        "key": record.key,
                        "protocol_id": record.protocol_id,
                        "language": record.language,
                        "source_version": record.source_version,
                    },
                )
            )
        self.client.upsert(self.collection, points=points, wait=True)
        self._records = {r.key: r for r in records}

    def search(self, query: str, allowed_keys: set[str], k: int) -> list[Candidate]:
        from qdrant_client import models

        if not allowed_keys:
            return []
        flt = models.Filter(must=[models.FieldCondition(key="key", match=models.MatchAny(any=sorted(allowed_keys)))])
        qvec = self.embedder.embed_query(query)
        idx, vals = sparse_terms(query)
        prefetch = [models.Prefetch(query=qvec, using=DENSE, filter=flt, limit=k)]
        if idx:
            prefetch.append(
                models.Prefetch(query=models.SparseVector(indices=idx, values=vals), using=SPARSE, filter=flt, limit=k)
            )
        hits = self.client.query_points(
            self.collection,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=flt,
            limit=k,
            with_payload=True,
            with_vectors=[DENSE],
        ).points
        out = []
        for hit in hits:
            record = self._records.get(hit.payload["key"])
            if record is None or record.key not in allowed_keys:
                continue  # defence in depth: never trust the index alone for access control
            # RRF scores are rank-based, not calibrated; use dense cosine as the [0, 1] relevance.
            dvec = hit.vector[DENSE] if isinstance(hit.vector, dict) else hit.vector
            cos = sum(a * b for a, b in zip(qvec, dvec, strict=True))
            out.append(Candidate(record, max(0.0, min(1.0, cos))))
        out.sort(key=lambda c: c.model_score, reverse=True)
        return out

    def drop(self) -> None:
        """Delete this retriever's collection once a newer corpus version has replaced it."""
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
