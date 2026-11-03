"""Loading and validating the Response Protocol Reference corpus."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .models import ProtocolRecord, ProtocolStatus
from .normalise import AliasData


class CorpusError(ValueError):
    pass


def load_protocols(path: Path) -> list[ProtocolRecord]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    records = [ProtocolRecord.model_validate(item) for item in raw["protocols"]]
    validate_corpus(records)
    return records


def validate_corpus(records: list[ProtocolRecord]) -> None:
    dupes = [k for k, n in Counter(r.key for r in records).items() if n > 1]
    if dupes:
        raise CorpusError(f"duplicate protocol records: {dupes}")
    active = Counter((r.protocol_id, r.language) for r in records if r.status == ProtocolStatus.ACTIVE)
    multi = [f"{pid}:{lang}" for (pid, lang), n in active.items() if n > 1]
    if multi:
        raise CorpusError(f"more than one active version for: {multi}")
    unsourced = [r.key for r in records if not (r.source_document and r.source_section and r.source_version)]
    if unsourced:
        raise CorpusError(f"records missing source provenance: {unsourced}")


def search_text(record: ProtocolRecord, aliases: AliasData) -> str:
    """Text the retrievers index. Built from descriptive metadata, never only the guidance body,
    so that retrieval quality does not depend on how the approved text happens to be worded."""
    parts = [
        record.title,
        record.disease,
        *record.disease_aliases,
        *aliases.disease_aliases.get(record.disease, []),
        *record.symptom_keywords,
        record.situation,
        record.action_stage.value.replace("_", " "),
        *aliases.stage_keywords.get(record.action_stage, []),
    ]
    if not record.placeholder:
        parts.append(record.approved_content)
    return " ".join(parts)


def rerank_text(record: ProtocolRecord) -> str:
    """Short, readable text for rerankers, which read the document rather than match keywords: title, situation
    and, when real, the approved content. Rerankers cost grows with length, so the keyword lists are left out."""
    parts = [f"{record.title}.", f"{record.situation}."]
    if not record.placeholder:
        parts.append(record.approved_content)
    return " ".join(parts)
