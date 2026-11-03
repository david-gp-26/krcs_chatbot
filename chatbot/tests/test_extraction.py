from datetime import date

import pytest
from fastapi.testclient import TestClient

from krcs_chatbot.api import create_app
from krcs_chatbot.config import DATA_DIR, Settings
from krcs_chatbot.extraction import AUTOFILL_THRESHOLD, Extractor, load_lexicon, with_verb_forms
from krcs_chatbot.extraction_eval import evaluate, load_cases, load_vocabulary
from krcs_chatbot.normalise import AliasData
from krcs_chatbot.pipeline import ResponseSupportPipeline
from krcs_chatbot.sources import FileCorpusSource

from .conftest import TODAY as CORPUS_TODAY

TODAY = date(2026, 10, 23)  # a Friday
VOCAB = load_vocabulary(DATA_DIR / "extraction_vocabulary_demo.json")


@pytest.fixture(scope="module")
def extractor(settings):
    return Extractor(load_lexicon(settings.lexicon_path), AliasData.load(settings.aliases_path))


def fields(extractor, text):
    r = extractor.extract(text, VOCAB, TODAY)
    return {k: f.value for k, f in r.fields.items() if f.autofill}, r


def test_kiswahili_report_with_place_count_and_onset(extractor):
    f, r = fields(extractor, "Watoto 5 wanaharisha na kutapika tangu jana, Ifo camp, Dadaab")
    assert f == {
        "symptoms": ["Diarrhea", "Vomiting"],
        "affected_count": 5,
        "onset_date": "2026-10-22",
        "region": "reg-dadaab",
        "location_name": "Ifo camp",
        "category": "Human Disease",
    }
    # "Dadaab" is the region and a sub-county of the same name: offered, not filled in
    assert r.fields["sub_county"].value == "Garissa-Dadaab" and not r.fields["sub_county"].autofill
    assert r.is_report and r.threat == "elevated" and "cluster" in r.danger_signs


def test_every_value_points_at_the_words_it_came_from(extractor):
    text = "We have 12 people with diarrhoea in block 4. 2 children died"
    _, r = fields(extractor, text)
    for f in r.fields.values():
        for e in f.evidence:
            assert text[e.start : e.end] == e.text
    assert [e.text for e in r.fields["affected_count"].evidence] == ["12 people"]
    assert r.fields["deaths_count"].value == 2 and r.threat == "high"


def test_negation_and_clause_boundaries(extractor):
    f, r = fields(extractor, "child coughing, no fever, no rash")
    assert f["symptoms"] == ["Cough"] and set(r.negated) == {"Fever (hot body)", "Rash"}
    f, _ = fields(extractor, "Hakuna homa lakini watu wanne wana kikohozi")
    assert f["symptoms"] == ["Cough"] and f["affected_count"] == 4
    f, _ = fields(extractor, "no one has died but 6 adults have headache")
    assert f["deaths_count"] == 0 and f["affected_count"] == 6


def test_numbers_in_words_dates_phones_and_place_names_are_told_apart(extractor):
    f, _ = fields(extractor, "Kuna watu kumi na wawili wenye homa katika kijiji cha Bura")
    assert f["affected_count"] == 12 and f["location_name"] == "kijiji cha Bura"
    f, _ = fields(extractor, "call me on 0712345678, 3 people sick with fever in block 9 since 20/10")
    assert f["affected_count"] == 3 and f["location_name"] == "block 9" and f["onset_date"] == "2026-10-20"
    f, _ = fields(extractor, "about 11 persons have diarrhea, one child is unconscious")
    assert f["affected_count"] == 11  # a total already includes the child


def test_uncertain_values_are_offered_not_filled(extractor):
    _, r = fields(extractor, "4 women and their babies have diarrhoea")
    assert r.fields["affected_count"].value == 4 and not r.fields["affected_count"].autofill
    assert not r.fields["sex"].autofill
    _, r = fields(extractor, "many people are coughing")
    assert "affected_count" not in r.fields and r.notes
    _, r = fields(extractor, "fever for two weeks in my mother")
    assert not r.fields["onset_date"].autofill  # weeks are too vague to fill in


def test_animal_events_exposure_and_category(extractor):
    f, r = fields(extractor, "Ng'ombe 10 wamekufa ghafla Fafi, watu walikula nyama ya mzoga na sasa wana homa")
    assert f["animal_exposure"] == "Handled sick or dead animal" and f["category"] == "All Disease"
    assert f["sub_county"] == "Garissa-Fafi" and f["region"] == "reg-dadaab"
    assert {"animal deaths", "sudden onset"} <= set(r.danger_signs)
    f, _ = fields(extractor, "two of my goats were bitten by a stray dog yesterday, the dog was foaming")
    assert f["animal_exposure"] == "Bite or scratch" and f["category"] == "Animal Disease"
    f, _ = fields(extractor, "child bitten by a dog in Liboi")
    assert f["category"] == "Human Disease"


def test_travel_history_is_not_the_place_or_onset(extractor):
    f, r = fields(extractor, "My husband came back from Kakuma 2 days ago and now has fever")
    assert "onset_date" not in f and "location_name" not in f
    assert any("travel" in n for n in r.notes)


def test_kiswahili_verb_forms_are_generated(extractor):
    assert {"anatapika", "wanatapika", "walitapika"} <= set(with_verb_forms(["kutapika"]))
    f, _ = fields(extractor, "Wagonjwa wawili wanapumua kwa shida")
    assert f["symptoms"] == ["Difficulty Breathing"] and f["affected_count"] == 2


def test_questions_and_chat_are_not_reports(extractor):
    for text in [
        "what should I do if I suspect cholera?",
        "where is the nearest clinic in Dadaab",
        "Habari, naomba msaada",
        "Show me all verified yellow fever cases",  # a disease name is not a symptom
    ]:
        f, r = fields(extractor, text)
        assert not r.is_report and f == {}, text


def test_the_bundled_sets_meet_the_spec_target(extractor):
    """AI/ML §7.1: >= 85% of filled-in values correct. A regression guard for the rules, not proof on real data."""
    for name in [
        "extraction_eval_dataset",
        "extraction_holdout_dataset",
        "extraction_holdout2_dataset",
        "extraction_krcs_cases",
    ]:
        report = evaluate(load_cases(DATA_DIR / f"{name}.jsonl"), extractor, VOCAB, TODAY)
        assert report["meets_target"], (name, report["autofill_accuracy_pct"], report["errors"])
        assert report["coverage_pct"] >= 90, name


# HTTP.


@pytest.fixture
def client(settings):
    s = Settings(service_token="t", refresh_seconds=0)
    p = ResponseSupportPipeline(
        s, clock=lambda: CORPUS_TODAY, source=FileCorpusSource(settings.corpus_path, settings.aliases_path)
    )
    with TestClient(create_app(p, s)) as c:
        yield c


def body(text, **extra):
    vocab = {"symptoms": VOCAB.symptoms, "regions": VOCAB.regions, "sub_counties": VOCAB.sub_counties}
    return {"text": text, "today": "2026-10-23", "vocabulary": vocab, "request_id": "r1", **extra}


def test_extract_endpoint(client):
    assert client.post("/extract", json=body("x")).status_code == 401
    r = client.post(
        "/extract",
        json=body("3 kids with fever and cough in Liboi since yesterday"),
        headers={"Authorization": "Bearer t"},
    )
    assert r.status_code == 200
    out = r.json()
    assert (
        out["request_id"] == "r1"
        and out["extractor"] == "rules-1.0"
        and out["autofill_threshold"] == AUTOFILL_THRESHOLD
    )
    assert out["is_report"] and out["intent"] == "signal_report"
    f = out["fields"]
    assert f["symptoms"]["value"] == ["Fever (hot body)", "Cough"] and f["symptoms"]["autofill"]
    assert f["affected_count"]["value"] == 3 and f["onset_date"]["value"] == "2026-10-22"
    assert f["sub_county"]["value"] == "Garissa-Liboi" and f["region"]["value"] == "reg-dadaab"
    assert f["symptoms"]["items"][0]["evidence"][0]["text"] == "fever"
    assert out["missing"] == ["location_name"]


def test_extract_names_diseases_but_leaves_classification_to_frappe(client):
    out = client.post(
        "/extract", json=body("Watoto 3 have fever and rash, maybe ni measles"), headers={"Authorization": "Bearer t"}
    ).json()
    assert [d["key"] for d in out["mentioned_diseases"]] == ["measles"]
    assert "suspected_disease" not in out["fields"]


def test_extract_validates_input(client):
    h = {"Authorization": "Bearer t"}
    assert client.post("/extract", json=body(""), headers=h).status_code == 422
    assert client.post("/extract", json=body("x" * 2001), headers=h).status_code == 422


def test_krcs_cases_place_names_stop_at_punctuation_and_groups_add_up(extractor):
    f, _ = fields(
        extractor, "Ifo 2 camp block 7, 4 children have severe diarrhea but NO vomiting and NO fever since yesterday."
    )
    assert f["location_name"] == "Ifo 2 camp, block 7" and f["affected_count"] == 4 and f["symptoms"] == ["Diarrhea"]
    f, _ = fields(
        extractor,
        "In Kalobeyei Settlement 2 Block B, 2 old people have high fever, and 1 child has severe cough with blood.",
    )
    assert f["affected_count"] == 3 and {"Cough", "Unexplained Bleeding"} <= set(f["symptoms"])
    _, r = fields(extractor, "Watu wengi wanaumwa hapa cambini karibu na kisima cha maji.")
    assert r.is_report and "affected_count" not in r.fields and "people sick" in r.danger_signs
