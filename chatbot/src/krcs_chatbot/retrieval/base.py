from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from ..models import ProtocolRecord


@dataclass
class Candidate:
    record: ProtocolRecord
    # Retriever-specific relevance in [0, 1]; reranking may replace it.
    model_score: float


class Retriever(Protocol):
    def index(self, records: Sequence[ProtocolRecord], texts: Sequence[str]) -> None:
        """(Re)build the index. texts[i] is the search text for records[i]."""

    def search(self, query: str, allowed_keys: set[str], k: int) -> list[Candidate]:
        """Return up to k candidates, restricted to records whose key is in allowed_keys."""
