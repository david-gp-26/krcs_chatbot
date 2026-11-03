"""Exercises the Qdrant hybrid code path in local in-memory mode with a deterministic embedder.

This checks wiring (indexing, sparse+dense fusion, access filtering), not semantic quality:
model quality is measured in Phase 2 with the real embedding models.
"""

import pytest

pytest.importorskip("qdrant_client")

from krcs_chatbot.pipeline import ChatRequest, ResponseSupportPipeline
from krcs_chatbot.retrieval.models import HashingEmbedder
from krcs_chatbot.retrieval.qdrant import QdrantHybridRetriever

from .conftest import TODAY


@pytest.fixture(scope="module")
def qdrant_pipeline(records, aliases, settings):
    embedder = HashingEmbedder()
    return ResponseSupportPipeline.from_records(
        records,
        aliases,
        settings,
        retriever_factory=lambda version: QdrantHybridRetriever(embedder, ":memory:", f"test_{version}"),
        clock=lambda: TODAY,
    )


def test_qdrant_answers(qdrant_pipeline):
    r = qdrant_pipeline.chat(ChatRequest("What should I do if I suspect cholera?", ["CHP"], "en"))
    assert r.outcome == "answer" and r.protocol.protocol_id == "cholera_immediate_action"


def test_qdrant_respects_access_filter(qdrant_pipeline):
    r = qdrant_pipeline.chat(ChatRequest("How do I collect a stool sample for cholera?", ["CHP"], "en"))
    keys = {s.record.key for s in r.ranked}
    assert not any(k.startswith("cholera_specimen_collection") for k in keys)
    assert not any(k.startswith(("measles_isolation", "malaria_follow_up")) for k in keys)


def test_qdrant_empty_allowed_set(qdrant_pipeline):
    assert qdrant_pipeline.index.retriever.search("cholera", set(), 5) == []
