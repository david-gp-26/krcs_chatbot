"""In-process BM25 retriever: the zero-dependency baseline for benchmarking and local development."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from ..models import ProtocolRecord
from ..normalise import tokenize
from .base import Candidate

K1 = 1.5
B = 0.75
# BM25 is unbounded; score / (score + SATURATION) maps it into [0, 1).
SATURATION = 6.0


class LexicalRetriever:
    def __init__(self) -> None:
        self._records: list[ProtocolRecord] = []
        self._tfs: list[Counter[str]] = []
        self._lengths: list[int] = []
        self._idf: dict[str, float] = {}
        self._avgdl = 0.0

    def index(self, records: Sequence[ProtocolRecord], texts: Sequence[str]) -> None:
        self._records = list(records)
        docs = [tokenize(t) for t in texts]
        self._tfs = [Counter(d) for d in docs]
        self._lengths = [len(d) for d in docs]
        self._avgdl = sum(self._lengths) / max(len(docs), 1)
        df = Counter(term for tf in self._tfs for term in tf)
        n = len(docs)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def _bm25(self, query_terms: list[str], i: int) -> float:
        tf, dl = self._tfs[i], self._lengths[i]
        score = 0.0
        for term in query_terms:
            f = tf.get(term)
            if not f:
                continue
            score += self._idf[term] * f * (K1 + 1) / (f + K1 * (1 - B + B * dl / self._avgdl))
        return score

    def search(self, query: str, allowed_keys: set[str], k: int) -> list[Candidate]:
        terms = list(dict.fromkeys(tokenize(query)))
        scored = []
        for i, record in enumerate(self._records):
            if record.key not in allowed_keys:
                continue
            s = self._bm25(terms, i)
            scored.append(Candidate(record, s / (s + SATURATION)))
        scored.sort(key=lambda c: c.model_score, reverse=True)
        return scored[:k]
