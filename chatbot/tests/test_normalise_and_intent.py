import pytest

from krcs_chatbot.intent import Intent, classify_intent
from krcs_chatbot.language import classify_language, detect_language
from krcs_chatbot.models import ActionStage
from krcs_chatbot.normalise import normalise, sheng_verb_root


def test_normalise():
    assert normalise("  Kipindupindu?!  CHOLERA—AWD ") == "kipindupindu cholera awd"


@pytest.mark.parametrize(
    "query, disease",
    [
        ("kipindupindu", "awd-cholera"),
        ("AWD outbreak", "awd-cholera"),
        ("kolera", "awd-cholera"),
        ("messles", "measles"),
        ("surua", "measles"),
        ("suspected ebola", "vhf"),
        ("homa ya manjano", "yellow-fever"),
        ("kimeta", "anthrax"),
        ("dog bite", "rabies"),
        ("kichaa cha mbwa", "rabies"),
        ("AFP in a child", "afp-polio"),
        ("meningitis", "meningococcal-meningitis"),
        ("RVF in livestock area", "rift-valley-fever"),
        ("covid 19", "covid-sari"),
    ],
)
def test_disease_aliases(aliases, query, disease):
    assert aliases.analyse(query).diseases == [disease]


def test_short_alias_requires_exact_token(aliases):
    assert aliases.analyse("awdx").diseases == []


def test_unsupported_disease(aliases):
    a = aliases.analyse("what about mpox")
    assert a.diseases == [] and a.unsupported_diseases == ["mpox"]


def test_similar_words_do_not_match_diseases(aliases):
    # "babies" is one letter from "rabies"; "measures" is close to "measles".
    assert aliases.analyse("babies with fever").diseases == []
    assert aliases.analyse("what measures should we take").diseases == []


def test_greeting_uses_display_names(aliases):
    labels = aliases.disease_labels()
    assert "Polio / acute flaccid paralysis (AFP)" in labels and "afp-polio" not in labels
    assert len(labels) == 11


def test_nested_stage_phrase_prefers_longest(aliases):
    assert aliases.analyse("malaria hatua za jamii").stages == [ActionStage.COMMUNITY_ACTION]
    assert aliases.analyse("hatua za haraka").stages == [ActionStage.IMMEDIATE_ACTION]


@pytest.mark.parametrize(
    "text, intent",
    [
        ("What should I do if I suspect cholera?", Intent.PROTOCOL_QUERY),
        ("We have five people vomiting in Block B.", Intent.SIGNAL_REPORT),
        ("Tuna watoto watatu wenye upele", Intent.SIGNAL_REPORT),
        ("3 cases of diarrhoea at the school, what should we do?", Intent.MIXED),
        ("habari", Intent.GREETING),
        ("kuna dawa ya malaria?", Intent.PROTOCOL_QUERY),
        ("cholera", Intent.PROTOCOL_QUERY),
    ],
)
def test_intent(text, intent):
    assert classify_intent(text).intent == intent


@pytest.mark.parametrize(
    "text, lang",
    [
        ("Nifanye nini nikishuku kipindupindu?", "sw"),
        ("What should I do if I suspect cholera?", "en"),
        ("cholera", "en"),
    ],
)
def test_language_detection(text, lang):
    assert detect_language(text) == lang


@pytest.mark.parametrize(
    "text, lang, variety",
    [
        ("Niko na suspected cholera cases tatu, nireport aje?", "sw", "sheng"),
        ("msee ameumwa na mbwa, nifanye aje", "sw", "sheng"),
        ("covid suspect amecollapse, nimpeleke wapi", "sw", "sheng"),
        ("Kuna suspected cholera cases tatu, reporting procedure ni gani?", "sw", "mixed"),
        ("what should I do na mgonjwa wa cholera?", "en", "mixed"),
        ("Nifanye nini nikishuku kipindupindu?", "sw", "sw"),
        ("What should I do if I suspect cholera?", "en", "en"),
        ("cholera", "en", "en"),
    ],
)
def test_sheng_and_mixed_detection(text, lang, variety):
    guess = classify_language(text)
    assert (guess.language, guess.variety) == (lang, variety)


@pytest.mark.parametrize(
    "token, root",
    [
        ("nireport", "report"),
        ("nimrefer", "refer"),
        ("amecollapse", "collapse"),
        ("nimcheki", "check"),
        ("cheki", "check"),
        ("ametestiwa", "test"),
        # Plain English and Kiswahili words are never changed.
        ("report", None),
        ("attest", None),
        ("protest", None),
        ("recall", None),
        ("ripoti", None),
        ("material", None),
    ],
)
def test_sheng_verb_root(token, root):
    assert sheng_verb_root(token) == root


@pytest.mark.parametrize(
    "query, stage",
    [
        ("mtoi ana measles nimrefer wapi", ActionStage.REFERRAL),
        ("nimcall nani kuhusu anthrax", ActionStage.NOTIFICATION),
        ("Niko na suspected cholera cases tatu, nireport aje?", ActionStage.NOTIFICATION),
        ("malaria patient, nimcheki tena lini?", ActionStage.FOLLOW_UP),
    ],
)
def test_sheng_stage_matching(aliases, query, stage):
    assert stage in aliases.analyse(query).stages


@pytest.mark.parametrize(
    "query, stage",
    [
        ("malria wat to do", ActionStage.IMMEDIATE_ACTION),
        ("rabies first aid", ActionStage.IMMEDIATE_ACTION),
        ("where do i take a cholera patient", ActionStage.REFERRAL),
        ("nimpeleke wapi mgonjwa", ActionStage.REFERRAL),
        ("how can families protect themselves from malaria", ActionStage.COMMUNITY_ACTION),
        ("check on a malaria patient after treatment", ActionStage.FOLLOW_UP),
    ],
)
def test_added_stage_phrases(aliases, query, stage):
    assert stage in aliases.analyse(query).stages


def test_fuzzy_phrase_needs_one_exact_word(aliases):
    # Every word one edit away is not enough: at least one word of the phrase must match exactly.
    assert ActionStage.IMMEDIATE_ACTION not in aliases.analyse("wat tu du").stages


def test_nested_how_can_i_tell_is_case_definition_not_notification(aliases):
    assert aliases.analyse("measles how can i tell").stages == [ActionStage.CASE_DEFINITION]


@pytest.mark.parametrize("query", ["nimcheki tena malaria", "hata sijui malaria"])
def test_common_words_are_not_fuzzy_stage_matches(aliases, query):
    stages = aliases.analyse(query).stages
    assert ActionStage.ISOLATION not in stages and ActionStage.IMMEDIATE_ACTION not in stages
