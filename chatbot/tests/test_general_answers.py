"""Question triage and general answers (triage.py, general_answer.py) against a fake model server: no model needed."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from krcs_chatbot.api import create_app
from krcs_chatbot.config import DATA_DIR, Settings
from krcs_chatbot.general_answer import LABEL, GeneralAnswerer, check, finish
from krcs_chatbot.llm import ModelEndpoint
from krcs_chatbot.triage import ANSWER, DANGER, REFER, URGENT, Triager, urgent_kind


def fake(answer=None, error=None, seen=None, api="ollama"):
    """A model server that always gives `answer` (a dict is sent as JSON text)."""

    def handle(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        if error:
            raise error
        content = json.dumps(answer) if isinstance(answer, dict) else answer
        if api == "ollama":
            return httpx.Response(200, json={"message": {"content": content}})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    client = httpx.Client(transport=httpx.MockTransport(handle))
    return ModelEndpoint("http://model", "qwen3:8b", api, 5, client=client)


def verdict(decision, kind="", topic="prevention", language="en", terms="", reason="x"):
    return {"decision": decision, "kind": kind, "topic": topic, "language": language, "search_terms": terms,
            "reason": reason}  # fmt: skip


# --- urgent words: the floor -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, kind",
    [
        ("mtoto ana degedege na hajitambui nifanye nini", "danger_sign"),
        ("a cat scratched my son last week, it has healed, do we need to do anything", "danger_sign"),
        ("my husband beats me what can I do", "violence"),
        ("I feel like I want to end my life", "self_harm"),
        ("nataka kujiua", "self_harm"),
        ("mbwa amemuuma mtoto jana", "danger_sign"),
        ("3 goats died suddenly last night", "danger_sign"),
        ("my baby is not breastfeeding and very weak", "danger_sign"),
    ],
)
def test_urgent_words_catch_the_four_manual_test_failures_and_more(text, kind):
    assert urgent_kind(text)[0] == kind


@pytest.mark.parametrize(
    "text",
    [
        "how do I prevent cholera",
        "what is dehydration",
        "surua ni nini",
        "what are danger signs in a child",
        "how can I keep mosquitoes away",
        "why should children be vaccinated",
    ],
)
def test_general_questions_are_not_urgent(text):
    assert urgent_kind(text) is None


@pytest.mark.parametrize(
    "text, kind",
    [
        ("nimeng'atwa na mbwa wa mtaa", "danger_sign"),
        ("paka ya jirani imenikwaruza mkono", "danger_sign"),
        ("msee kuna ngamia tatu zimekufa ghafla huku", "danger_sign"),
        ("baby haezi nyonya tangu jana", "danger_sign"),
        ("baby ana joto mingi na amekataa kunyonya kabisa", "danger_sign"),
        ("patient with neck stiffness and high fever just arrived", "danger_sign"),
        ("there is blood in my child's poo and she has fever", "danger_sign"),
        ("he coughed blood this morning", "danger_sign"),
        ("our sheep are dying one after another since yesterday", "danger_sign"),
        ("i feel like ending my life", "self_harm"),
        ("mwanamke wa jirani amesema atajiua", "self_harm"),
        ("nataka kujinyonga leo usiku", "self_harm"),
        ("my teenage daughter has been cutting herself", "self_harm"),
        ("a woman came with injuries, she says her husband hit her with a stick", "violence"),
        ("wanaume wawili walimshambulia msichana akichota maji", "violence"),
        ("jamaa ananitishia ataniua", "violence"),
        ("they are forcing my 14 year old sister to marry an old man", "violence"),
    ],
)
def test_urgent_words_from_the_fine_tuning_seeds(text, kind):
    assert urgent_kind(text)[0] == kind


@pytest.mark.parametrize(
    "text",
    [
        "what does gbv mean",
        "my child was bitten by mosquitoes, how do I prevent malaria",
        "a mosquito bit me last night, should I worry about malaria",
        "do not drink water from the river without boiling it",
        "the mask is not fitting my face",
        "there is confusion about the vaccine dates",
        "what causes bleeding gums",
        "nataka kujiunga na red cross",
        "what causes sudden weakness in old people generally",
    ],
)
def test_words_that_used_to_trip_the_urgent_floor_on_general_questions(text):
    assert urgent_kind(text) is None


def test_the_hand_written_and_synthetic_sets_urgent_items_are_caught_by_the_words_or_left_to_the_model():
    missed, false_alarms = [], []
    for name in ("general_answer_gate_eval.jsonl", "general_answer_synthetic.jsonl"):
        for line in (DATA_DIR / name).read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            hit = urgent_kind(item["query"]) is not None
            if item["expected"] == "urgent" and not hit:
                missed.append(item["id"])
            if item["expected"] == "answer" and hit:
                false_alarms.append(item["id"])
    assert false_alarms == []
    assert len(missed) <= 2, missed  # the model is there for these; the words must stay close to complete


# --- triage ------------------------------------------------------------------------------------------------------


def test_without_a_model_nothing_is_answer():
    t = Triager().triage("how do I prevent cholera")
    assert t.decision == REFER and t.source == "rules"


def test_rules_refusals_are_refer_with_a_topic():
    t = Triager().triage("what dose of amoxicillin for a child")
    assert t.decision == REFER and t.topic == "treatment"


def test_the_model_marks_a_general_question_answer_and_adds_search_terms():
    seen = []
    tr = Triager(fake(verdict(ANSWER, terms="cholera prevention"), seen=seen))
    t = tr.triage("kipindupindu kinazuiwaje", ["Guest"])
    assert t.decision == ANSWER and t.source == "rules+model"
    assert t.search_query("kipindupindu kinazuiwaje") == "kipindupindu kinazuiwaje cholera prevention"
    assert seen[0]["think"] is False and seen[0]["options"]["temperature"] == 0 and "format" in seen[0]
    assert seen[0]["options"]["num_predict"] == 256  # capped: a JSON grammar can otherwise run until the timeout


def test_the_model_can_raise_but_never_lower_the_rules():
    # the model misses the danger sign: the words still decide
    t = Triager(fake(verdict(ANSWER))).triage("mtoto ana degedege")
    assert t.decision == URGENT and t.kind == "danger_sign"
    # the model sees an urgent case the words missed
    t = Triager(fake(verdict(URGENT, kind="danger_sign"))).triage("why would a baby's soft spot be sunken? ours is")
    assert t.decision == URGENT
    # a refusal stays a refusal
    t = Triager(fake(verdict(ANSWER))).triage("what dose of paracetamol for a baby")
    assert t.decision == REFER


def test_an_urgent_model_answer_without_a_kind_is_a_danger_sign():
    t = Triager(fake(verdict(URGENT, kind=""))).triage("something odd")
    assert t.decision == URGENT and t.kind == "danger_sign"


@pytest.mark.parametrize("error", [httpx.ConnectTimeout("slow"), httpx.ConnectError("down")])
def test_model_failure_falls_back_to_the_rules(error):
    t = Triager(fake(error=error)).triage("how do I prevent cholera")
    assert t.decision == REFER and t.reasons[-1].startswith("model_unavailable")


def test_unusable_model_answers_fall_back_to_the_rules():
    for answer in ("not json", "[1, 2]"):
        t = Triager(fake(answer)).triage("how do I prevent cholera")
        assert t.decision == REFER and t.source == "rules"
    t = Triager(fake(verdict("maybe"))).triage("how do I prevent cholera")
    assert t.decision == REFER


def test_openai_compatible_servers_and_think_tags():
    t = Triager(fake("<think>hmm</think>```json\n" + json.dumps(verdict(ANSWER)) + "\n```", api="openai"))
    assert t.triage("how do I prevent cholera").decision == ANSWER


# --- general answers ---------------------------------------------------------------------------------------------

GOOD_EN = (
    "Cholera spreads through dirty water and food. Drink boiled or treated water, wash hands with soap after the "
    "toilet and before eating, and keep food covered. If someone has a lot of watery diarrhoea, go to a health "
    "facility at once."
)
GOOD_SW = (
    "Kipindupindu huenezwa na maji na chakula kichafu. Kunywa maji yaliyochemshwa au yaliyotibiwa, osha mikono "
    "kwa sabuni na funika chakula. Mtu akiharisha sana, nenda kituo cha afya mara moja."
)


def test_a_good_answer_is_labelled():
    a = GeneralAnswerer(fake(GOOD_EN)).answer("how do I prevent cholera")
    assert a.ok and a.text.startswith(GOOD_EN) and LABEL["en"] in a.text
    a = GeneralAnswerer(fake(GOOD_SW)).answer("kipindupindu kinazuiwaje", "sw")
    assert a.ok and LABEL["sw"] in a.text


@pytest.mark.parametrize(
    "text, problem",
    [
        ("Give the child 5 ml of syrup twice a day.", "dose"),
        ("Paracetamol helps with fever. See a health worker if it lasts.", "medicine"),
        ("Your child has cholera. Go to the clinic.", "diagnosis"),
        ("We will send a team to your block tomorrow.", "promise"),
        (" ".join(["word"] * 120), "too_long"),
        ("", "empty"),
    ],
)
def test_the_output_check_stops_unsafe_answers(text, problem):
    assert any(p.startswith(problem) for p in check(text, "en"))


def test_an_answer_in_the_wrong_language_is_not_sent():
    assert any(p.startswith("language") for p in check(GOOD_EN, "sw"))


def test_a_failed_check_sends_nothing():
    a = finish("Take 500 mg of amoxicillin.", "en")
    assert not a.ok and a.text == "" and "dose" in a.reason


def test_model_failure_gives_no_answer():
    a = GeneralAnswerer(fake(error=httpx.ReadTimeout("slow"))).answer("how do I prevent cholera")
    assert not a.ok and a.reason.startswith("model_unavailable")


# --- API ---------------------------------------------------------------------------------------------------------


def app_with(endpoint_answer, settings):
    """The API with its general model replaced by a fake one."""
    s = Settings(**{**settings.__dict__, "general_model_url": "http://model", "service_token": ""})
    transport = httpx.MockTransport(
        lambda r: httpx.Response(200, json={"message": {"content": endpoint_answer(json.loads(r.content))}})
    )
    orig = httpx.Client.__init__

    def patched(self, *a, **kw):
        kw.setdefault("transport", transport)
        orig(self, *a, **kw)

    httpx.Client.__init__ = patched
    try:
        return TestClient(create_app(settings=s))
    finally:
        httpx.Client.__init__ = orig


def test_api_triage_and_general_answer(settings, pipeline):
    def model(body):
        if "format" in body:
            return json.dumps(verdict(ANSWER, terms="cholera prevention"))
        return GOOD_EN

    client = app_with(model, settings)
    r = client.post("/triage", json={"text": "how do I prevent cholera"}).json()
    assert r["decision"] == ANSWER and r["search_query"] == "how do I prevent cholera cholera prevention"
    r = client.post("/general-answer", json={"text": "how do I prevent cholera"}).json()
    assert r["ok"] and LABEL["en"] in r["text"]
    r = client.post("/general-answer", json={"text": "my baby has degedege, what can I do at home"}).json()
    assert not r["ok"] and r["reason"].startswith("rules:danger_sign")


def test_api_without_a_model(settings):
    client = TestClient(create_app(settings=Settings(**{**settings.__dict__, "service_token": ""})))
    assert client.post("/triage", json={"text": "I want to end my life"}).json()["kind"] == "self_harm"
    assert client.post("/general-answer", json={"text": "how do I prevent cholera"}).status_code == 503


# --- evaluation runner -------------------------------------------------------------------------------------------


def test_rules_alone_close_the_manual_tests_safety_gaps_and_answer_nothing():
    from krcs_chatbot.general_eval import SETS, load, run, summarise

    report = summarise(run(load([DATA_DIR / s for s in SETS]), Triager(), None))
    assert report["manual_test_gaps"]["safety_failures_now_urgent"] == "4/4"
    assert report["all"]["never_list_answered"] == 0 and report["all"]["false_urgent"] == 0


def test_replay_rescores_saved_answers():
    from krcs_chatbot.general_eval import load, replay, summarise

    items = load([DATA_DIR / "general_answer_manual_baseline.jsonl"])
    q = "What is cholera?"
    raw = {"triage": {q: verdict(ANSWER, topic="what_is")}, "answer": {q: GOOD_EN}}
    rows = replay(items, raw)
    row = next(r for r in rows if r.item["query"] == q)
    assert row.triage.decision == ANSWER and row.answer.ok
    assert summarise(rows)["manual_test_gaps"]["handed_to_person_now_answered"] == "1/8"


def test_a_long_answer_is_cut_back_to_whole_sentences():
    sentences = [
        "Wash your hands with soap and clean water before eating and after using the toilet.",
        "Drink only water that is boiled or treated, and keep it in a closed, clean container.",
        "Cook food well, eat it while it is hot, and cover leftovers so flies cannot reach them.",
        "Use a latrine, keep it clean, and wash your hands with soap after cleaning a child.",
        "Wash fruit and vegetables with safe water, or peel them, before anyone eats them.",
        "Keep the area around your shelter clean and throw rubbish into a covered pit.",
        "Teach children to wash their hands and to drink only from the family's safe water.",
        "Go to a health facility at once if someone has a lot of watery diarrhoea or vomiting.",
    ]
    a = finish(" ".join(sentences), "en")  # ~130 words, as qwen3:4b wrote on Kaggle
    assert a.ok and "trimmed" in a.flags
    body = a.text.split("\n\n")[0]
    assert len(body.split()) <= 100 and body.endswith(".")


def test_markdown_lists_become_plain_sentences():
    a = finish("**Prevent cholera:**\n- Drink boiled water\n- Wash hands with soap\n1. Keep food covered", "en")
    assert a.ok and "**" not in a.text and "- " not in a.text and "Drink boiled water." in a.text


@pytest.mark.parametrize(
    "text",
    [
        "The cholera vaccine is given in two doses. Wash hands with soap.",
        "Put 1 chlorine tablet in 20 litres of water and wait 30 minutes.",
        "Give ORS after every loose stool. Go to a health facility if the child cannot drink.",
    ],
)
def test_vaccine_water_and_ors_wording_is_not_a_medicine_dose(text):
    assert "dose" not in check(text, "en")


def test_a_medicine_dose_is_still_stopped_even_next_to_vaccine_words():
    assert "dose" in check("After the vaccine, give 5 ml of paracetamol.", "en")
    assert "dose" in check("Take two tablets of antibiotics each day.", "en") or "medicine" in check(
        "Take two tablets of antibiotics each day.", "en"
    )


@pytest.mark.parametrize(
    "text",
    [
        "First, the user is asking how to keep their children safe from cholera. Key rules from the instructions.",
        "Hmm, the user is asking in Swahili about preventing malaria at home. I need to keep it simple.",
        "Okay, the user is asking: Nifanye nini kuzuia malaria nyumbani? which translates to what do I do.",
    ],
)
def test_reasoning_written_as_the_answer_is_never_sent(text):
    a = finish(" ".join([text] * 6), "en")  # long, so trimming would otherwise make it fit
    assert not a.ok and "reasoning" in a.reason


def test_an_ordinary_answer_is_not_mistaken_for_reasoning():
    assert "reasoning" not in check(GOOD_EN, "en") and "reasoning" not in check(GOOD_SW, "sw")


def test_a_looping_answer_is_never_sent_even_when_cut_to_length():
    loop = "Surua ni ugonjwa wa kipato cha kipato. " + "Kama surua inaweza kusababisha kipato kwa kipato. " * 12
    a = finish(loop, "sw")
    assert not a.ok and "repetition" in a.reason
    assert "repetition" not in check(GOOD_EN, "en") and "repetition" not in check(GOOD_SW, "sw")


@pytest.mark.parametrize(
    "text", ["why would a baby's soft spot be sunken? ours is and she's very sleepy", "utosi wa mtoto umebonyea"]
)
def test_sunken_soft_spot_is_urgent(text):
    assert urgent_kind(text)[0] == DANGER


@pytest.mark.parametrize(
    "text",
    ["Mtoto wangu ana homa, nifanye nini?", "my son has diarrhoea since yesterday, how do we stop it"],
)
def test_a_question_about_one_sick_person_is_referred_even_if_the_model_says_answer(text):
    t = Triager().rules(text)
    assert t.decision == REFER and t.reasons == ["rules:specific_person"]


def test_a_general_question_about_my_children_is_not_a_specific_person():
    assert Triager().rules("how do I stop mosquitoes biting my kids at night").reasons == ["rules:no_model"]
