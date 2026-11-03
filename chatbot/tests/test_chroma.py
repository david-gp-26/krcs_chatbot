"""Exercises the Chroma hybrid code path in-memory with a deterministic embedder.

This checks wiring (indexing, dense + BM25 fusion, access filtering, calibration), not semantic quality:
model quality is measured by krcs_chatbot.benchmark with the real embedding models.
"""

import pytest

pytest.importorskip("chromadb")

from krcs_chatbot.pipeline import ChatRequest, ResponseSupportPipeline
from krcs_chatbot.retrieval.base import Candidate
from krcs_chatbot.retrieval.chroma import Calibration, ChromaHybridRetriever, collection_name
from krcs_chatbot.retrieval.models import HashingEmbedder, _rescored

from .conftest import TODAY


@pytest.fixture(scope="module")
def chroma_pipeline(records, aliases, settings):
    embedder = HashingEmbedder()
    return ResponseSupportPipeline.from_records(
        records,
        aliases,
        settings,
        retriever_factory=lambda version: ChromaHybridRetriever(embedder, "", f"test_{version}"),
        clock=lambda: TODAY,
    )


def test_chroma_answers(chroma_pipeline):
    r = chroma_pipeline.chat(ChatRequest("What should I do if I suspect cholera?", ["CHP"], "en"))
    assert r.outcome == "answer" and r.protocol.protocol_id == "cholera_immediate_action"


def test_chroma_respects_access_filter(chroma_pipeline):
    r = chroma_pipeline.chat(ChatRequest("How do I collect a stool sample for cholera?", ["CHP"], "en"))
    keys = {s.record.key for s in r.ranked}
    assert not any(k.startswith("cholera_specimen_collection") for k in keys)
    assert not any(k.startswith(("measles_isolation", "malaria_follow_up")) for k in keys)


def test_chroma_serves_role_specific_case_definition(chroma_pipeline):
    chp = chroma_pipeline.chat(ChatRequest("measles case definition", ["CHP"], "en"))
    officer = chroma_pipeline.chat(ChatRequest("measles case definition", ["Surveillance Officer"], "en"))
    assert chp.protocol.protocol_id == "measles_case_definition"
    assert officer.protocol.protocol_id == "measles_case_definition_standard"


def test_chroma_empty_allowed_set(chroma_pipeline):
    assert chroma_pipeline.index.retriever.search("cholera", set(), 5) == []


def test_reload_drops_superseded_collection(records, aliases, settings):
    from krcs_chatbot.sources import CorpusBundle

    retrievers = []

    def factory(version):
        retrievers.append(ChromaHybridRetriever(HashingEmbedder(), "", f"reload_{version}"))
        return retrievers[-1]

    pipeline = ResponseSupportPipeline(settings, retriever_factory=factory, clock=lambda: TODAY)
    pipeline.load(CorpusBundle(records, aliases, version="v1"))
    pipeline.load(CorpusBundle(records, aliases, version="v2"))
    names = {c.name for c in retrievers[1].client.list_collections()}
    assert retrievers[1].collection_name in names and retrievers[0].collection_name not in names


def test_calibration_maps_floor_and_ceiling():
    cal = Calibration(0.4, 0.8)
    assert cal(0.3) == 0.0 and cal(0.8) == 1.0 and cal(0.6) == pytest.approx(0.5) and cal(0.95) == 1.0


def test_collection_name_is_valid_for_chroma():
    assert collection_name("response_protocols_5ddfe127:x") == "response_protocols_5ddfe127-x"
    assert len(collection_name("a")) >= 3


def test_reranker_drops_unscored_tail(records):
    cands = [Candidate(r, 0.5) for r in records[:5]]
    out = _rescored(cands, [0.1, 0.9], top_n=2)
    assert [c.record.key for c in out] == [records[1].key, records[0].key]
