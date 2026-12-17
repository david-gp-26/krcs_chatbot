"""Model-assisted extraction (model_extraction.py) against a fake OpenAI-compatible server: no model needed."""

import json
from datetime import date

import httpx
import pytest

from krcs_chatbot.config import DATA_DIR
from krcs_chatbot.extraction import CONFLICT, Extractor, load_lexicon
from krcs_chatbot.extraction_eval import load_vocabulary
from krcs_chatbot.model_extraction import MODEL, ModelExtractor
from krcs_chatbot.normalise import AliasData

TODAY = date(2026, 10, 23)
VOCAB = load_vocabulary(DATA_DIR / "extraction_vocabulary_demo.json")


@pytest.fixture(scope="module")
def rules(settings):
    return Extractor(load_lexicon(settings.lexicon_path), AliasData.load(settings.aliases_path))


def model(rules, answer=None, error=None, seen=None):
    def handle(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        if error:
            raise error
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(answer)}}]})

    client = httpx.Client(transport=httpx.MockTransport(handle))
    return ModelExtractor(rules, "http://model/v1", "gemma3:4b", 5, client=client)


def test_grounded_model_values_fill_what_the_rules_missed(rules):
    text = "my 2 kids have a running stomach and itchiness since yesterday"
    base = rules.extract(text, VOCAB, TODAY)
    assert base.fields["symptoms"].value == ["Diarrhea"]
    answer = {
        "is_report": True,
        "symptoms": [
            {"id": "Diarrhea", "quote": "running stomach"},
            {"id": "itching", "quote": "itchiness"},
        ],
        "affected_count": {"value": 2, "quote": "2 kids"},
    }
    r = model(rules, answer).extract(text, VOCAB, TODAY)
    s = r.fields["symptoms"]
    assert s.value == ["Diarrhea", "Itching"] and s.autofill
    assert s.items[-1]["method"] == "model"
    assert r.extractor == "rules-1.0+model:gemma3:4b" and r.to_dict()["extractor"] == r.extractor


def test_values_without_the_reporters_words_are_dropped(rules):
    text = "people in Hagdera block C are sick"
    answer = {
        "is_report": True,
        "symptoms": [{"id": "Cough", "quote": "coughing badly"}],  # not in the message
        "affected_count": {"value": 15, "quote": "15 people"},  # invented
        "sub_county": {"value": "Garissa-Dadaab", "quote": "Hagdera"},  # grounded, in the vocabulary
        "sex": {"value": "Other", "quote": "people"},  # not an allowed option
        "onset_date": {"value": "2020-01-01", "quote": "people"},  # too old
    }
    r = model(rules, answer).extract(text, VOCAB, TODAY)
    assert "symptoms" not in r.fields and "affected_count" not in r.fields
    assert "sex" not in r.fields and "onset_date" not in r.fields
    assert "sub_county" not in r.fields and "region" not in r.fields  # a camp name is not a sub-county


def test_a_sub_county_the_message_names_fills_in_its_region(rules):
    answer = {"is_report": True, "symptoms": [], "sub_county": {"value": "Garissa-Fafi", "quote": "in Fafi"}}
    r = model(rules, answer).extract("children sick in Fafi near the borehole", VOCAB, TODAY)
    assert r.fields["sub_county"].value == "Garissa-Fafi" and r.fields["sub_county"].autofill
    assert r.fields["region"].value == "reg-dadaab"


def test_a_model_place_name_that_is_only_a_sub_county_is_dropped(rules):
    text = "3 people with fever in Fafi"
    answer = {"is_report": True, "symptoms": [], "location_name": {"value": "Fafi", "quote": "Fafi"}}
    r = model(rules, answer).extract(text, VOCAB, TODAY)
    assert "location_name" not in r.fields


def test_one_phrase_gives_one_symptom(rules):
    text = "Lokichogio: 14 sick with bloody diarrhoea"
    base = rules.extract(text, VOCAB, TODAY)
    assert base.fields["symptoms"].value == ["Bloody Stool"]
    answer = {"is_report": True, "symptoms": [{"id": "Diarrhea", "quote": "bloody diarrhoea"}]}
    r = model(rules, answer).extract(text, VOCAB, TODAY)
    assert r.fields["symptoms"].value == ["Bloody Stool"]


def test_symptoms_without_their_own_words_are_only_suggested(rules):
    text = "Wiki hii watu kumi wameugua kipindupindu kambi ya Ifo"
    answer = {"is_report": True, "symptoms": [{"id": "Diarrhea", "quote": "kipindupindu"}]}
    r = model(rules, answer).extract(text, VOCAB, TODAY)
    assert "symptoms" not in r.fields or "Diarrhea" not in r.fields["symptoms"].value
    assert any(n.startswith("model suggests Diarrhea") for n in r.notes)


def test_a_suggested_danger_symptom_still_raises_the_danger_sign(rules):
    text = "an old man is vomiting with blood since morning"
    answer = {"is_report": True, "symptoms": [{"id": "Unexplained Bleeding", "quote": "vomiting with blood"}]}
    r = model(rules, answer).extract(text, VOCAB, TODAY)
    assert "bleeding" in r.danger_signs


def test_agreement_fills_in_an_unsure_rules_value(rules):
    text = "my uncle has been coughing for like three weeks"
    base = rules.extract(text, VOCAB, TODAY)
    onset = base.fields.get("onset_date")
    assert onset is not None and not onset.autofill
    answer = {"is_report": True, "symptoms": [], "onset_date": {"value": onset.value, "quote": "three weeks"}}
    r = model(rules, answer).extract(text, VOCAB, TODAY)
    assert r.fields["onset_date"].value == onset.value and r.fields["onset_date"].autofill


def test_raw_answers_are_kept_when_asked(rules):
    answer = {"is_report": False, "symptoms": []}
    ex = model(rules, answer)
    ex.raw_log = {}
    ex.extract("hello", VOCAB, TODAY)
    assert ex.raw_log == {"hello": answer}


def test_ids_outside_frappes_vocabulary_are_dropped(rules):
    answer = {"is_report": True, "symptoms": [{"id": "Malaria", "quote": "fever"}]}
    r = model(rules, answer).extract("one child with fever", VOCAB, TODAY)
    assert r.fields["symptoms"].value == ["Fever (hot body)"]


def test_disagreement_asks_the_reporter_instead_of_filling_in(rules):
    text = "4 children with fever in Ifo 2, sorry I mean 5 children"
    base = rules.extract(text, VOCAB, TODAY)
    assert base.fields["affected_count"].autofill
    answer = {"is_report": True, "symptoms": [], "affected_count": {"value": 5, "quote": "5 children"}}
    r = model(rules, answer).extract(text, VOCAB, TODAY)
    f = r.fields["affected_count"]
    assert f.value == base.fields["affected_count"].value and f.confidence == CONFLICT and not f.autofill
    assert "affected_count" in r.missing
    assert any("model disagrees on affected_count" in n for n in r.notes)


def test_agreement_keeps_the_rules_value(rules):
    text = "8 people with cough in Liboi"
    answer = {"is_report": True, "symptoms": [], "affected_count": {"value": 8, "quote": "8 people"}}
    r = model(rules, answer).extract(text, VOCAB, TODAY)
    assert r.fields["affected_count"].method != "model" and r.fields["affected_count"].autofill


def test_animal_deaths_from_the_model_make_it_a_report(rules):
    text = "Many dead birds found near the market in Dadaab town this morning"
    answer = {
        "is_report": True,
        "symptoms": [],
        "animal_deaths": {"value": True, "quote": "dead birds"},
        "category": {"value": "Animal Disease", "quote": "dead birds"},
    }
    r = model(rules, answer).extract(text, VOCAB, TODAY)
    assert "animal deaths" in r.danger_signs and r.threat == "high" and r.is_report
    assert r.fields["category"].value == "Animal Disease"


def test_danger_symptoms_from_the_model_raise_the_threat(rules):
    text = "a woman bleeding from gums and nose"
    answer = {"is_report": True, "symptoms": [{"id": "Unexplained Bleeding", "quote": "bleeding from gums"}]}
    r = model(rules, answer).extract(text, VOCAB, TODAY)
    assert "bleeding" in r.danger_signs and r.threat == "high"


@pytest.mark.parametrize(
    "error, answer",
    [(httpx.ConnectError("down"), None), (httpx.ReadTimeout("slow"), None), (None, "not json at all")],
)
def test_model_trouble_returns_the_rules_answer(rules, error, answer):
    text = "6 people vomiting in Fafi"
    base = rules.extract(text, VOCAB, TODAY)
    r = model(rules, answer, error).extract(text, VOCAB, TODAY)
    assert {k: v.value for k, v in r.fields.items()} == {k: v.value for k, v in base.fields.items()}
    assert r.extractor == "rules-1.0" and r.notes[-1].startswith("model unavailable")


def test_request_uses_json_schema_and_the_callers_vocabulary(rules):
    seen = []
    model(rules, {"is_report": False, "symptoms": []}, seen=seen).extract("hello", VOCAB, TODAY)
    body = seen[0]
    assert body["temperature"] == 0 and body["response_format"]["type"] == "json_schema"
    prompt = body["messages"][1]["content"]
    assert "Garissa-Fafi" in prompt and "Fever (hot body)" in prompt and "2026-10-23" in prompt


def test_api_uses_the_model_when_configured(settings, monkeypatch):
    from fastapi.testclient import TestClient

    from krcs_chatbot import api

    answer = {"is_report": True, "symptoms": [{"id": "Rash", "quote": "rash"}]}
    real = httpx.Client

    def fake_client(*a, **k):
        return real(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(answer)}}]})
            )
        )

    monkeypatch.setattr(api.httpx, "Client", fake_client)
    s = settings.__class__(**{**settings.__dict__, "extraction_model_url": "http://model/v1"})
    app = api.create_app(settings=s)
    monkeypatch.undo()  # the model client is made in create_app; the test client must be a real one
    with TestClient(app) as c:
        headers = {"Authorization": f"Bearer {s.service_token}"} if s.service_token else {}
        body = {"text": "3 children with rash", "vocabulary": {"symptoms": [{"id": "Rash", "label": "Rash"}]}}
        out = c.post("/extract", json=body, headers=headers).json()
    assert out["extractor"].startswith("rules-1.0+model:")
    assert out["fields"]["symptoms"]["value"] == ["Rash"]


def test_ollama_api_turns_thinking_off(rules):
    seen = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, json.loads(request.content)))
        answer = {"is_report": True, "symptoms": [{"id": "Rash", "quote": "rash"}]}
        return httpx.Response(200, json={"message": {"content": json.dumps(answer)}})

    client = httpx.Client(transport=httpx.MockTransport(handle))
    m = ModelExtractor(rules, "http://ollama:11434", "qwen3:4b", 5, client=client, api="ollama")
    r = m.extract("3 children with rash", VOCAB, TODAY)
    path, body = seen[0]
    assert path == "/api/chat" and body["think"] is False and body["format"]["type"] == "object"
    assert r.fields["symptoms"].value == ["Rash"]


def test_replay_scores_saved_answers_without_a_server(rules):
    from krcs_chatbot.model_extraction import ReplayExtractor

    text = "my 2 kids have a running stomach and itchiness since yesterday"
    saved = {text: {"is_report": True, "symptoms": [{"id": "Itching", "quote": "itchiness"}]}}
    r = ReplayExtractor(rules, saved, "qwen3:14b").extract(text, VOCAB, TODAY)
    assert "Itching" in r.fields["symptoms"].value and r.extractor == "rules-1.0+model:qwen3:14b"
    missing = ReplayExtractor(rules, saved, "qwen3:14b").extract("hello", VOCAB, TODAY)
    assert missing.notes[-1].startswith("model unavailable")


def test_a_place_name_differing_only_in_punctuation_agrees(rules):
    text = "Ifo 2 camp block 7, 4 children have severe diarrhea since yesterday"
    base = rules.extract(text, VOCAB, TODAY)
    assert base.fields["location_name"].autofill
    place = {"value": "Ifo 2 camp, block 7", "quote": "Ifo 2 camp"}
    answer = {"is_report": True, "symptoms": [], "location_name": place}
    r = model(rules, answer).extract(text, VOCAB, TODAY)
    assert r.fields["location_name"].autofill


def test_a_misspelt_sub_county_is_not_a_place_name(rules):
    text = "a man with fever and bleeding in Lokichoggio"
    answer = {"is_report": True, "symptoms": [], "location_name": {"value": "Lokichoggio", "quote": "Lokichoggio"}}
    r = model(rules, answer).extract(text, VOCAB, TODAY)
    assert "location_name" not in r.fields or r.fields["location_name"].method != "model"


def test_children_alone_is_not_an_age_group(rules):
    text = "4 children have diarrhea in Ifo camp"
    answer = {"is_report": True, "symptoms": [], "age_group": {"value": "1-4 years", "quote": "children"}}
    assert "age_group" not in model(rules, answer).extract(text, VOCAB, TODAY).fields
    answer = {"is_report": True, "symptoms": [], "age_group": {"value": "Under 1", "quote": "a baby"}}
    r = model(rules, answer).extract("a baby has diarrhea in Ifo camp", VOCAB, TODAY)
    assert r.fields["age_group"].value == "Under 1"


def test_the_number_that_died_is_not_the_number_sick(rules):
    text = "Sheep are dying in numbers in Fafi, maybe 30 so far, and they bleed from the nose"
    answer = {
        "is_report": True,
        "symptoms": [],
        "affected_count": {"value": 30, "quote": "maybe 30"},
        "deaths_count": {"value": 30, "quote": "30"},
    }
    r = model(rules, answer).extract(text, VOCAB, TODAY)
    f = r.fields.get("affected_count")
    assert f is None or f.method != "model"
