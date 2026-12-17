"""Field extraction from a free-text report (AI/ML Design Spec §3.1, MVP rule-based tier; SRS H.12).

A community member describes what is happening in their own words ("watoto 5 wanaharisha tangu jana, Ifo
camp, Dadaab"). This module finds the Case Report fields the message states and, for each one, how sure it
is and which words it came from:

- symptoms (Frappe Symptom ids), affected_count, deaths_count, category, age_group, sex, animal_exposure,
  onset_date, region, sub_county, location_name;
- for the desk only: diseases the reporter names ("cholera"), danger signs and a threat level.

Rules, not a language model (decision of 8 Oct, tracker M-25): every value points at the words it came from
(source grounding), nothing is filled in that the message does not say, and the same message always gives the
same result. Values below AUTOFILL_THRESHOLD (AI/ML §7.1: 70%) are returned but must not be filled in; the
caller asks for them instead. Disease classification is not done here: Frappe classifies every Case Report
from its symptoms, age group and animal exposure (surveillance.case_definitions), so extraction only has to
capture those inputs.

The vocabulary (symptoms, regions, sub-counties) comes from the caller, so Frappe stays the source of truth.
Everyday words for each symptom come from data/symptom_lexicon.json. Select values are Case Report's own
options; the caller drops any its schema does not have.
"""

from __future__ import annotations

import difflib
import json
import re
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from .intent import classify_intent
from .language import detect_language
from .normalise import FUZZY_CUTOFF, FUZZY_MIN_LEN, AliasData

EXTRACTOR = "rules-1.0"
AUTOFILL_THRESHOLD = 0.70

# Confidence by kind of evidence. Fixed values, checked on the evaluation set (krcs_chatbot.extraction_eval);
# to be recalibrated against officer-confirmed reports once the pilot produces them (AI/ML §7.1).
EXACT = 0.95  # a Frappe name, a digit next to its noun, a written date
ALIAS = 0.90  # a lexicon word, a number word next to its noun
PATTERN = 0.85
LIKELY = 0.80
FUZZY = 0.75  # a misspelt word
WEAK = 0.65  # below the threshold: offered, not filled in
CONFLICT = 0.50


NEGATIONS = {
    "no",
    "not",
    "without",
    "never",
    "none",
    "nobody",
    "denies",
    "dont",
    "don't",
    "doesnt",
    "doesn't",
    "didnt",
    "didn't",
    "isnt",
    "isn't",
    "arent",
    "aren't",
    "hakuna",
    "bila",
    "hana",
    "hawana",
    "sina",
    "hatuna",
    "hakuwa",
    "hawakuwa",
    "si",
}
NEGATION_WINDOW = 3  # tokens before a term, within its comma-separated segment (NegEx-style)
CLAUSE_WORDS = {"but", "however", "lakini", "ila"}

# Nouns a count can belong to ("5 children", "watu 10"). Group nouns (families, households) are not people.
PEOPLE = {
    "people",
    "persons",
    "person",
    "cases",
    "case",
    "patients",
    "patient",
    "children",
    "child",
    "kids",
    "kid",
    "babies",
    "baby",
    "infants",
    "infant",
    "adults",
    "adult",
    "men",
    "man",
    "women",
    "woman",
    "boys",
    "boy",
    "girls",
    "girl",
    "students",
    "student",
    "pupils",
    "pupil",
    "residents",
    "refugees",
    "elderly",
    "daughters",
    "sons",
    "brothers",
    "sisters",
    "neighbours",
    "neighbors",
    "mama",
    "watu",
    "mtu",
    "watoto",
    "mtoto",
    "wagonjwa",
    "mgonjwa",
    "wanaume",
    "mwanaume",
    "wanawake",
    "mwanamke",
    "wavulana",
    "mvulana",
    "wasichana",
    "msichana",
    "wanafunzi",
    "mwanafunzi",
    "wakazi",
    "wakimbizi",
    "kesi",
    "visa",
    "wazee",
    "mzee",
    "vijana",
    "kijana",
    "watoi",
    "mtoi",
    "mke",
    "mume",
    "mwanangu",
    "wanangu",
    "binti",
    "dada",
    "kaka",
    "bibi",
    "babu",
}
# Counts of these are totals: "about 11 persons ..., one child is unconscious" is 11, not 12.
GENERAL_PEOPLE = {"people", "persons", "cases", "patients", "residents", "watu", "wagonjwa", "kesi", "visa", "wakazi"}
SINGULAR_PEOPLE = {
    "person",
    "patient",
    "child",
    "kid",
    "baby",
    "infant",
    "adult",
    "man",
    "woman",
    "boy",
    "girl",
    "son",
    "daughter",
    "mother",
    "father",
    "husband",
    "wife",
    "student",
    "pupil",
    "dad",
    "mum",
    "mom",
    "brother",
    "sister",
    "uncle",
    "aunt",
    "grandmother",
    "grandfather",
    "neighbour",
    "neighbor",
    "mtu",
    "mtoto",
    "mgonjwa",
    "mwanaume",
    "mwanamke",
    "mvulana",
    "msichana",
    "mwanafunzi",
    "mzee",
    "kijana",
    "mama",
    "baba",
    "mtoi",
    "mke",
    "mume",
    "mwanangu",
    "binti",
    "dada",
    "kaka",
    "bibi",
    "babu",
}
# Kiswahili has no articles: "mama mjamzito ana homa" is one pregnant woman, without "a" or "my".
SW_SINGULAR = {
    "mtu",
    "mtoto",
    "mgonjwa",
    "mama",
    "baba",
    "mzee",
    "kijana",
    "mwanamke",
    "mwanaume",
    "mvulana",
    "msichana",
    "mwanafunzi",
    "mtoi",
    "mwanangu",
}
# "he has fever", "yeye ana homa": a person, as much as a noun is
THIRD_PERSON = {"he", "she", "him", "yeye"}
# "I have fever", "nina homa": the reporter is the one person affected.
FIRST_PERSON_SINGULAR = {"i", "nina", "mimi", "naumwa", "nimekuwa", "nimeanza"}
SICK_WORDS = {"sick", "ill", "unwell", "wagonjwa", "wanaumwa", "wameugua", "wanaugua", "anaumwa", "ameugua"}
# "2 old people ... and 1 child": "people" with an age word is a group, not the total
AGE_WORDS = {"old", "elderly", "young", "wazee", "wazima"}
ANIMALS = {
    "animals",
    "animal",
    "cows",
    "cow",
    "cattle",
    "goats",
    "goat",
    "sheep",
    "camels",
    "camel",
    "donkeys",
    "donkey",
    "chickens",
    "chicken",
    "hens",
    "poultry",
    "dogs",
    "dog",
    "cats",
    "cat",
    "livestock",
    "herd",
    "calves",
    "calf",
    "pigs",
    "pig",
    "monkey",
    "monkeys",
    "wanyama",
    "mnyama",
    "ng'ombe",
    "ngombe",
    "mbuzi",
    "kondoo",
    "ngamia",
    "punda",
    "kuku",
    "mbwa",
    "paka",
    "mifugo",
    "ndama",
    "nguruwe",
    "tumbili",
    "mzoga",
}
FIRST_PERSON = {"i", "me", "my", "we", "us", "our", "mimi", "sisi", "wangu", "wetu", "yangu", "yetu", "nina", "tuna"}
POSSESSIVE = {
    "my",
    "our",
    "his",
    "her",
    "their",
    "a",
    "an",
    "one",
    "the",
    "wangu",
    "wetu",
    "wake",
    "wao",
    "mmoja",
    "yangu",
}
VAGUE = {"many", "several", "lots", "most", "numerous", "wengi", "kadhaa", "wengine", "others", "dozens", "hundreds"}

DEATH = {
    "died",
    "dead",
    "deaths",
    "death",
    "dying",
    "die",
    "passed",
    "wamekufa",
    "amekufa",
    "walikufa",
    "alikufa",
    "wamefariki",
    "amefariki",
    "walifariki",
    "alifariki",
    "vifo",
    "kifo",
    "waliokufa",
    "aliyekufa",
    "aliyefariki",
    "waliofariki",
    "kufa",
    "wanakufa",
    "anakufa",
}
SINGULAR_DEATH = {"amekufa", "alikufa", "amefariki", "alifariki", "aliyekufa", "aliyefariki", "kifo", "anakufa"}

BITE = {
    "bitten",
    "bit",
    "bite",
    "bites",
    "scratched",
    "scratch",
    "aliumwa",
    "ameumwa",
    "waliumwa",
    "wameumwa",
    "ameng'atwa",
    "aling'atwa",
    "kung'atwa",
    "wameng'atwa",
    "amemng'ata",
    "alimng'ata",
    "alikwaruzwa",
    "kukwaruzwa",
}
CONTACT = {
    "ate",
    "eaten",
    "eat",
    "eating",
    "slaughtered",
    "slaughter",
    "skinned",
    "skinning",
    "handled",
    "touched",
    "butchered",
    "carcass",
    "meat",
    "walikula",
    "alikula",
    "wamekula",
    "amekula",
    "kula",
    "kuchinja",
    "walichinja",
    "alichinja",
    "nyama",
    "mzoga",
    "walishika",
    "alishika",
    "kugusa",
    "waligusa",
}
SICK_OR_DEAD = DEATH | {"sick", "ill", "mgonjwa", "wagonjwa", "mzoga", "carcass"}
CONTACT_WINDOW = 12  # tokens, within one sentence: "8 cows died ..., the herders skinned them"
# The biting animal comes after a passive verb ("bitten by a dog", "aliumwa na mbwa") and before an active one
# ("a dog bit", "mbwa alimng'ata"); the other animal nearby, if any, is the patient ("my goats were bitten").
PASSIVE_BITE = {"bitten", "scratched"}

INFANT = {"baby", "babies", "infant", "infants", "newborn", "newborns", "kichanga", "vichanga", "wachanga", "mchanga"}
ADULT = {"adults", "adult", "elderly", "wazee", "mzee", "wazima"}
CHILD = {
    "children",
    "child",
    "kids",
    "kid",
    "watoto",
    "mtoto",
    "pupils",
    "students",
    "wanafunzi",
    "boys",
    "girls",
    "wavulana",
    "wasichana",
    "watoi",
    "mtoi",
}
YEARS = {"years", "year", "yrs", "yr", "yo"}
MONTHS = {"months", "month", "miezi", "mwezi"}

MALE = {
    "men",
    "man",
    "boys",
    "boy",
    "male",
    "males",
    "wanaume",
    "mwanaume",
    "wavulana",
    "mvulana",
    "son",
    "sons",
    "husband",
}
FEMALE = {
    "women",
    "woman",
    "girls",
    "girl",
    "female",
    "females",
    "wanawake",
    "mwanamke",
    "wasichana",
    "msichana",
    "daughter",
    "daughters",
    "wife",
    "pregnant",
    "mjamzito",
}
# Relatives only say the patient's sex after "my", "our"...: "I am a mother, my child..." is about the child.
KIN_MALE = {"dad", "father", "brother", "uncle", "grandfather", "baba", "mume", "kaka", "babu"}
KIN_FEMALE = {"mum", "mom", "mother", "sister", "aunt", "grandmother", "mama", "mke", "dada", "binti", "bibi"}
NEUTRAL_PEOPLE = {
    "people",
    "persons",
    "children",
    "kids",
    "babies",
    "infants",
    "patients",
    "cases",
    "watu",
    "watoto",
    "wagonjwa",
    "watoi",
}
PREGNANT = {"pregnant", "pregnancy", "mjamzito", "ujauzito", "mimba"}

# Where someone travelled from is history for the desk, not where the event is or when it started.
TRAVEL = {
    "came",
    "come",
    "arrived",
    "travelled",
    "traveled",
    "returned",
    "visited",
    "alitoka",
    "alikuja",
    "amerudi",
    "alirudi",
    "amesafiri",
    "alisafiri",
    "wametoka",
    "walitoka",
}
# Danger signs with no Frappe Symptom of their own.
CONVULSIONS = {"convulsions", "convulsing", "convulsion", "fits", "seizures", "seizure", "degedege", "kifafa"}

TODAY = {"today", "leo", "tonight"}
YESTERDAY = {"yesterday", "jana"}
DAY_BEFORE = {"juzi"}
DAYS = {"days", "day", "siku"}
WEEKS = {"weeks", "week", "wiki"}
AGO = {"ago", "zilizopita", "iliyopita", "zimepita", "sasa", "now"}
WITHIN = {"in", "within", "ndani"}  # "50 died in two days": a duration, not when it started
SINCE = {"since", "for", "past", "last", "tangu", "kwa"}
WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
    "jumatatu": 0,
    "jumanne": 1,
    "jumatano": 2,
    "alhamisi": 3,
    "ijumaa": 4,
    "jumamosi": 5,
    "jumapili": 6,
}

PLACE_HEADS = {
    "camp",
    "block",
    "village",
    "kijiji",
    "kambi",
    "market",
    "soko",
    "school",
    "shule",
    "hospital",
    "clinic",
    "borehole",
    "estate",
    "zone",
    "ward",
    "mtaa",
    "town",
    "mji",
    "settlement",
    "centre",
    "center",
    "dispensary",
    "kisima",
    "sokoni",
    "manyatta",
    "boma",
    "site",
    "section",
    "sector",
    "kitongoji",
}
PLACE_AFTER = {"block", "zone", "ward", "section", "sector", "village", "kijiji", "kambi", "kitongoji", "mtaa"}
PLACE_LINKS = {"of", "cha", "ya", "la", "wa"}
PREPOSITIONS = {"in", "at", "near", "from", "around", "kwenye", "katika", "huko", "karibu", "pale", "kule", "hapa"}
STOPWORDS = (
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "in",
        "at",
        "on",
        "to",
        "for",
        "from",
        "with",
        "by",
        "near",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "has",
        "have",
        "had",
        "there",
        "this",
        "that",
        "these",
        "those",
        "it",
        "they",
        "he",
        "she",
        "we",
        "i",
        "my",
        "our",
        "their",
        "his",
        "her",
        "who",
        "which",
        "very",
        "also",
        "since",
        "please",
        "help",
        "sick",
        "ill",
        "na",
        "ya",
        "wa",
        "za",
        "la",
        "cha",
        "kwa",
        "ni",
        "kuna",
        "tuna",
        "wana",
        "ana",
        "huko",
        "hapa",
        "pale",
        "katika",
        "kwenye",
        "tangu",
        "sana",
        "pia",
        "wote",
        "hii",
        "hiyo",
        "hao",
        "wao",
        "yetu",
        "wetu",
        "karibu",
        "main",
        "local",
        "same",
        "new",
        "old",
        "big",
        "small",
    }
    | PEOPLE
    | ANIMALS
    | DEATH
    | VAGUE
    | TODAY
    | YESTERDAY
    | DAYS
    | WEEKS
    | set(WEEKDAYS)
)
SUDDEN = {"sudden", "suddenly", "ghafla", "ghafula"}

UNITS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "moja": 1,
    "mmoja": 1,
    "mbili": 2,
    "wawili": 2,
    "tatu": 3,
    "watatu": 3,
    "nne": 4,
    "wanne": 4,
    "tano": 5,
    "watano": 5,
    "sita": 6,
    "saba": 7,
    "nane": 8,
    "wanane": 8,
    "tisa": 9,
}
TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "kumi": 10,
    "ishirini": 20,
    "thelathini": 30,
    "arobaini": 40,
    "hamsini": 50,
    "sitini": 60,
    "sabini": 70,
    "themanini": 80,
    "tisini": 90,
}

# Symptom names (key = name without "(...)", lower-case) that count as danger signs, and their label.
DANGER_SYMPTOMS = {
    "unexplained bleeding": "bleeding",
    "bloody stool": "bloody stool",
    "stiff neck": "neurological signs",
    "confusion or unconsciousness": "neurological signs",
    "sudden weakness of arm or leg": "neurological signs",
    "bulging soft spot": "neurological signs",
    "difficulty breathing": "difficulty breathing",
    "dehydration": "dehydration",
}
HIGH_THREAT = {"deaths", "bleeding", "neurological signs", "animal deaths", "convulsions"}


_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")
_CLAUSE_BREAK = re.compile(r"[.;!?\n]")
_SEGMENT_BREAK = re.compile(r"[,.;!?\n()]")
_DATE = re.compile(r"(?<![\d/.-])(\d{1,2})[/.-](\d{1,2})(?:[/.-](\d{2}|\d{4}))?(?![\d/.-])")
_NOT_A_COUNT = re.compile(r"\d{1,2}:\d{2}|\+?\d[\d ]{7,}\d")


def _fold(text: str) -> str:
    """Fold to lower-case ASCII-ish letters without changing length, so token offsets stay valid."""
    out = []
    for ch in text:
        if ch in "’‘`":
            out.append("'")
            continue
        base = "".join(c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c)).lower()
        out.append(base[0] if base and (base[0].isalnum() or base[0] == "'") else " ")
    return "".join(out)


def words(phrase: str) -> tuple[str, ...]:
    return tuple(_TOKEN.findall(_fold(phrase)))


def symptom_key(label: str) -> str:
    """'Fever (hot body)' -> 'fever'."""
    return " ".join(words(re.sub(r"\([^)]*\)", "", label)))


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int
    clause: int
    segment: int
    capital: bool  # written with a capital letter in the original message


def tokenize(text: str) -> list[Token]:
    folded = _fold(text)
    clause_breaks = [m.start() for m in _CLAUSE_BREAK.finditer(text)]
    segment_breaks = [m.start() for m in _SEGMENT_BREAK.finditer(text)]
    out: list[Token] = []
    clause = segment = ci = si = 0
    for m in _TOKEN.finditer(folded):
        while ci < len(clause_breaks) and clause_breaks[ci] < m.start():
            clause, ci = clause + 1, ci + 1
        while si < len(segment_breaks) and segment_breaks[si] < m.start():
            segment, si = segment + 1, si + 1
        w = m.group()
        if w in CLAUSE_WORDS:
            clause += 1
            segment += 1
        out.append(Token(w, m.start(), m.end(), clause, segment, text[m.start()].isupper()))
    return out


@dataclass
class Evidence:
    text: str
    start: int
    end: int

    def to_dict(self) -> dict:
        return {"text": self.text, "start": self.start, "end": self.end}


@dataclass
class Found:
    value: object
    confidence: float
    evidence: list[Evidence] = field(default_factory=list)
    method: str = "rule"
    items: list[dict] = field(default_factory=list)  # per symptom, for list values

    @property
    def autofill(self) -> bool:
        return self.confidence >= AUTOFILL_THRESHOLD

    def to_dict(self) -> dict:
        d = {
            "value": self.value,
            "confidence": round(self.confidence, 2),
            "autofill": self.autofill,
            "method": self.method,
            "evidence": [e.to_dict() for e in self.evidence],
        }
        if self.items:
            d["items"] = self.items
        return d


@dataclass
class Extraction:
    text: str
    language: str
    intent: str
    fields: dict[str, Found]
    mentioned_diseases: list[dict]
    danger_signs: list[str]
    negated: list[str]
    notes: list[str]
    latency_ms: float = 0.0
    question: bool = False  # asked as a question, with no count of people (intent router: protocol_query)
    extractor: str = EXTRACTOR  # "rules-1.0", or "rules-1.0+model:<name>" when a model helped (model_extraction)

    @property
    def is_report(self) -> bool:
        keys = {"symptoms", "affected_count", "deaths_count", "animal_exposure"}
        deaths = {"deaths", "animal deaths", "convulsions", "people sick"} & set(self.danger_signs)
        # "what should I do about cholera?" names a disease but reports nothing
        named = self.mentioned_diseases and self.intent != "protocol_query"
        if self.question and not ({"deaths", "animal deaths"} & set(self.danger_signs)):
            # "Can I give amoxicillin to a child with cough?" asks; the caller may still treat a question
            # typed into a report as a report
            return False
        return bool(named or deaths or keys & self.fields.keys())

    @property
    def threat(self) -> str:
        if HIGH_THREAT & set(self.danger_signs):
            return "high"
        return "elevated" if self.danger_signs else "routine"

    @property
    def confidence(self) -> float:
        """Mean over the three core fields of AI/ML §1.4 (what, how many, where); a missing one counts as 0."""
        core = ("symptoms", "affected_count", "region")
        return round(sum(self.fields[k].confidence if k in self.fields else 0.0 for k in core) / len(core), 2)

    @property
    def missing(self) -> list[str]:
        """Case Report fields a report needs that this message does not fill in (caller's schema decides)."""
        needed = ("symptoms", "affected_count", "region", "sub_county", "location_name", "category", "onset_date")
        return [k for k in needed if k not in self.fields or not self.fields[k].autofill]

    def to_dict(self) -> dict:
        return {
            "extractor": self.extractor,
            "language": self.language,
            "intent": self.intent,
            "is_report": self.is_report,
            "fields": {k: v.to_dict() for k, v in self.fields.items()},
            "mentioned_diseases": self.mentioned_diseases,
            "danger_signs": self.danger_signs,
            "threat": self.threat,
            "negated": self.negated,
            "notes": self.notes,
            "confidence": self.confidence,
            "missing": self.missing,
            "autofill_threshold": AUTOFILL_THRESHOLD,
            "latency_ms": round(self.latency_ms, 2),
        }


@dataclass
class Vocabulary:
    """What the caller's Frappe has: Symptom, Region and Sub County records (id + label), optional aliases."""

    symptoms: list[dict] = field(default_factory=list)  # {id, label, category?, aliases?}
    regions: list[dict] = field(default_factory=list)  # {id, label, aliases?}
    sub_counties: list[dict] = field(default_factory=list)  # {id, label, region, aliases?}


def load_lexicon(path: Path) -> dict:
    """{symptom key: [phrases]}, plus "_composite": {phrase: [symptom keys]} for phrases naming several."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict = {key: with_verb_forms(phrases) for key, phrases in raw["symptoms"].items()}
    out["_not_symptoms"] = list(raw.get("not_symptoms", []))
    out["_composite"] = {
        form: keys
        for phrase, keys in raw.get("composite", {}).items()
        if not phrase.startswith("_")
        for form in with_verb_forms([phrase])
    }
    return out


# Kiswahili subject + tense prefixes for a "ku-" infinitive: kutapika -> anatapika, wanatapika, alitapika...
VERB_PREFIXES = ("ana", "wana", "ame", "wame", "ali", "wali", "ata", "wata", "nina", "tuna", "una", "mna", "ni", "tu")


def with_verb_forms(phrases: list[str]) -> list[str]:
    """Each "ku-" verb phrase in its conjugated forms too, so the lexicon lists the infinitive only."""
    out = list(phrases)
    for p in phrases:
        first, _, rest = p.partition(" ")
        if first.startswith("ku") and len(first) > 4:
            out.extend(f"{pre}{first[2:]}{' ' + rest if rest else ''}" for pre in VERB_PREFIXES)
    return list(dict.fromkeys(out))


class Extractor:
    def __init__(self, lexicon: dict[str, list[str]], aliases: AliasData | None = None):
        self.lexicon = lexicon
        self.aliases = aliases

    def extract(self, text: str, vocabulary: Vocabulary, today: date, language: str | None = None) -> Extraction:
        started = time.perf_counter()
        intent = classify_intent(text)
        run = _Run(text, vocabulary, today, self.lexicon)
        run.go()
        mentioned = []
        if self.aliases:
            analysis = self.aliases.analyse(text)
            for key in analysis.diseases:
                mentioned.append({"key": key, "label": self.aliases.labels.get(key, key), "supported": True})
            for key in analysis.unsupported_diseases:
                mentioned.append({"key": key, "label": key, "supported": False})
        return Extraction(
            text=text,
            language=language or detect_language(text),
            intent=intent.intent.value,
            question=intent.intent.value == "protocol_query" and "question" in intent.signals,
            fields=run.fields,
            mentioned_diseases=mentioned,
            danger_signs=run.danger_signs(),
            negated=run.negated,
            notes=run.notes,
            latency_ms=(time.perf_counter() - started) * 1000,
        )


class _Run:
    def __init__(self, text: str, vocab: Vocabulary, today: date, lexicon: dict[str, list[str]]):
        self.text = text
        self.vocab = vocab
        self.today = today
        self.lexicon = lexicon
        self.tokens = tokenize(text)
        self.used: set[int] = set()  # token indexes already explained by a field
        self.fields: dict[str, Found] = {}
        self.negated: list[str] = []
        self.notes: list[str] = []
        self.bite_animals: set[int] = set()
        self.area_tokens: set[int] = set()  # region / sub-county names
        self.symptom_tokens: set[int] = set()
        self.dead_animals: set[int] = set()
        self.sudden = False
        self.convulsions = False
        self.people_sick = False
        self.vague_count = False
        self.vague_deaths = False
        self.animal_deaths = False
        self._mark_non_counts()
        # "he came from Kakuma 2 days ago": travel history, kept for the desk, never the place or the onset
        self.travel = {t.segment for t in self.tokens if t.text in TRAVEL}
        for seg in sorted(self.travel):
            toks = [t for t in self.tokens if t.segment == seg]
            self.notes.append(f"travel mentioned: {self.text[toks[0].start : toks[-1].end]!r}")

    def ev(self, i: int, j: int | None = None) -> Evidence:
        j = i if j is None else j
        a, b = self.tokens[i].start, self.tokens[j].end
        return Evidence(self.text[a:b], a, b)

    def word(self, i: int) -> str:
        return self.tokens[i].text if 0 <= i < len(self.tokens) else ""

    def death_only_clause(self, i: int) -> bool:
        """The sentence around token i reports deaths and no symptom."""
        clause = [k for k in range(len(self.tokens)) if self.same_clause(i, k)]
        return any(self.word(k) in DEATH for k in clause) and not any(k in self.symptom_tokens for k in clause)

    def in_travel(self, offset: int) -> bool:
        return any(t.segment in self.travel for t in self.tokens if t.start <= offset < t.end)

    def same_segment(self, i: int, j: int) -> bool:
        return 0 <= j < len(self.tokens) and self.tokens[i].segment == self.tokens[j].segment

    def same_clause(self, i: int, j: int) -> bool:
        return 0 <= j < len(self.tokens) and self.tokens[i].clause == self.tokens[j].clause

    def negated_at(self, i: int) -> bool:
        seg = self.tokens[i].segment
        for k in range(max(0, i - NEGATION_WINDOW), i):
            if self.tokens[k].segment == seg and self.tokens[k].text in NEGATIONS:
                return True
        return False

    def find(self, phrase: tuple[str, ...], fuzzy: bool = False):
        """Unused occurrences of a phrase: (start index, end index, exact?). The last word may be plural
        ("rashes"). With fuzzy: one misspelt word, or a two-word phrase split by one word ("red itchy eyes")."""
        n = len(phrase)
        out = []
        last = phrase[-1]
        for i in range(len(self.tokens) - n + 1):
            if (  # the word in between may belong to another symptom: "red itchy eyes"
                fuzzy
                and n == 2
                and i + 2 < len(self.tokens)
                and self.word(i) == phrase[0]
                and self.word(i + 2) == phrase[1]
                and i not in self.used
                and i + 2 not in self.used
                and self.word(i + 1) not in NEGATIONS
                and self.tokens[i].segment == self.tokens[i + 2].segment
            ):
                out.append((i, i + 2, False))
                continue
            if any(k in self.used for k in range(i, i + n)):
                continue
            window = tuple(t.text for t in self.tokens[i : i + n])
            if window[:-1] == phrase[:-1] and window[-1] in (last, f"{last}s", f"{last}es"):
                out.append((i, i + n - 1, True))
            elif (
                fuzzy
                and n == 1
                and len(phrase[0]) >= FUZZY_MIN_LEN
                and len(window[0]) >= FUZZY_MIN_LEN
                and window[0] not in STOPWORDS
                and difflib.SequenceMatcher(None, phrase[0], window[0]).ratio() >= FUZZY_CUTOFF
            ):
                out.append((i, i, False))
        return out

    def _mark_non_counts(self) -> None:
        """Numbers inside dates, times and phone numbers are never counts."""
        spans = [m.span() for m in _NOT_A_COUNT.finditer(self.text)] + [m.span() for m in _DATE.finditer(self.text)]
        self.blocked = {i for i, t in enumerate(self.tokens) if any(a <= t.start < b for a, b in spans)}

    def number_at(self, i: int) -> tuple[int, int, bool] | None:
        """(value, last index, written in digits?) for a number starting at token i."""
        if i in self.blocked or i in self.used or i >= len(self.tokens):
            return None
        w = self.tokens[i].text
        if w.isdigit():
            return (int(w), i, True) if len(w) <= 6 else None
        if w in TENS:
            value, last = TENS[w], i
            if self.word(i + 1) == "na" and self.word(i + 2) in UNITS:  # kumi na mbili
                value, last = value + UNITS[self.word(i + 2)], i + 2
            elif (
                self.word(i + 1) in UNITS
                and TENS[w] >= 20
                and w.isascii()
                and w in {"twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"}
            ):  # twenty five
                value, last = value + UNITS[self.word(i + 1)], i + 1
            return value, last, False
        if w == "mia" and self.word(i + 1) in UNITS:  # mia mbili = 200
            return 100 * UNITS[self.word(i + 1)], i + 1, False
        if w in {"hundred"}:
            return 100, i, False
        if w in UNITS:
            return UNITS[w], i, False
        return None

    def go(self) -> None:
        self.exposure()
        self.symptoms()
        self.onset()
        self.age()
        self.deaths()
        self.count()
        self.places()
        self.category()
        self.sex()
        self.sudden = any(t.text in SUDDEN for t in self.tokens)
        self.convulsions = any(t.text in CONVULSIONS and not self.negated_at(i) for i, t in enumerate(self.tokens))
        self.people_sick = any(
            t.text in SICK_WORDS
            and not self.negated_at(i)
            and any(self.word(k) in PEOPLE or self.word(k) in ANIMALS for k in range(i - 3, i + 1))
            for i, t in enumerate(self.tokens)
        )
        # Context alone is not a report: "where is the clinic in Dadaab?", "vaccine for my baby?"
        reported = {"symptoms", "affected_count", "deaths_count", "animal_exposure"} & self.fields.keys()
        if not reported and not self.animal_deaths and not self.convulsions and not self.people_sick:
            for key in ("region", "sub_county", "location_name", "onset_date", "category", "age_group", "sex"):
                self.fields.pop(key, None)

    def symptoms(self) -> None:
        phrases = []
        for s in self.vocab.symptoms:
            key = symptom_key(s["label"])
            for p in {s["label"], key}:
                phrases.append((words(p), s, EXACT))
            for p in [*self.lexicon.get(key, []), *(s.get("aliases") or [])]:
                phrases.append((words(p), s, ALIAS))
        phrases = [p for p in phrases if p[0]]
        phrases.sort(key=lambda p: (-len(" ".join(p[0])), -p[2]))
        found: dict[str, dict] = {}
        # "yellow fever", "acute flaccid paralysis": a disease's name, not a symptom the reporter saw
        for name in sorted(self.lexicon.get("_not_symptoms", []), key=len, reverse=True):
            for i, j, _ in self.find(words(name)):
                self.used.update(range(i, j + 1))
        by_key = {symptom_key(s["label"]): s for s in self.vocab.symptoms}
        for phrase, keys in sorted(self.lexicon.get("_composite", {}).items(), key=lambda kv: -len(kv[0])):
            for i, j, _ in self.find(words(phrase)):
                self.used.update(range(i, j + 1))
                if self.negated_at(i):
                    continue
                for s in (by_key[k] for k in keys if k in by_key):
                    item = found.setdefault(
                        s["id"], {"id": s["id"], "label": s["label"], "confidence": ALIAS, "at": i, "evidence": []}
                    )
                    item["evidence"].append(self.ev(i, j))
        for fuzzy in (False, True):
            for phrase, s, conf in phrases:
                if fuzzy and len(phrase) > 2:
                    continue
                for i, j, exact in self.find(phrase, fuzzy=fuzzy):
                    self.used.update(range(i, j + 1))
                    if self.negated_at(i):
                        self.negated.append(s["label"])
                        continue
                    c = conf if exact else FUZZY
                    item = found.setdefault(
                        s["id"], {"id": s["id"], "label": s["label"], "confidence": 0.0, "at": i, "evidence": []}
                    )
                    item["confidence"] = max(item["confidence"], c)
                    item["at"] = min(item["at"], i)
                    item["evidence"].append(self.ev(i, j))
        self.symptom_tokens = {
            k
            for x in found.values()
            for e in x["evidence"]
            for k, t in enumerate(self.tokens)
            if e.start <= t.start < e.end
        }
        if not found:
            return
        items = sorted(found.values(), key=lambda x: x["at"])
        keep = [x for x in items if x["confidence"] >= AUTOFILL_THRESHOLD]
        self.fields["symptoms"] = Found(
            value=[x["id"] for x in keep] or [x["id"] for x in items],
            confidence=min(x["confidence"] for x in (keep or items)),
            evidence=[e for x in items for e in x["evidence"]],
            method="lexicon",
            items=[
                {
                    "id": x["id"],
                    "label": x["label"],
                    "confidence": x["confidence"],
                    "evidence": [e.to_dict() for e in x["evidence"]],
                }
                for x in items
            ],
        )
        self.symptom_keys = {symptom_key(x["label"]) for x in keep}

    def deaths(self) -> None:
        for i, t in enumerate(self.tokens):
            if t.text not in DEATH or i in self.used:
                continue
            # whose death: the nearest person or animal named before it in the sentence ("20 goats ... have died")
            before = [
                k
                for k in range(i - 1, -1, -1)
                if self.same_clause(i, k) and (self.word(k) in PEOPLE or self.word(k) in ANIMALS)
            ]
            animal_near = bool(before) and self.word(before[0]) in ANIMALS
            if animal_near:
                self.animal_deaths = True
                self.dead_animals.add(before[0])
            if self.negated_at(i) or self.word(i - 1) in {"no", "hakuna"} or self.word(i - 2) in {"no", "hakuna"}:
                self._set_deaths(0, ALIAS, i, i)
                continue
            # a number just before ("2 died", "2 children died") or after ("vifo 2", "wamekufa watatu")
            for k in (i - 1, i - 2, i - 3, i + 1, i + 2):
                if not self.same_clause(i, k) or (k < i and any(self.word(m) in DEATH for m in range(k + 1, i))):
                    continue
                num = self.number_at(k)
                if num and (k < i or k <= i + 2):
                    value, last, digits = num
                    if k < i and last >= i:
                        continue
                    self.used.update(range(k, last + 1))
                    self._set_deaths(value, EXACT if digits else ALIAS, min(i, k), max(i, last), add=True)
                    break
            else:
                if t.text in SINGULAR_DEATH or (self.word(i - 1) in SINGULAR_PEOPLE and self.word(i - 2) in POSSESSIVE):
                    self._set_deaths(
                        1, LIKELY, max(0, i - 2) if self.word(i - 1) in SINGULAR_PEOPLE else i, i, add=True
                    )
                elif not animal_near:
                    self.vague_deaths = True
            self.used.add(i)

    def _set_deaths(self, value: int, conf: float, i: int, j: int, add: bool = False) -> None:
        prev = self.fields.get("deaths_count")
        if prev and add and prev.value:
            prev.value += value
            prev.confidence = min(prev.confidence, conf, LIKELY)
            prev.evidence.append(self.ev(i, j))
        elif not prev or (add and value):
            self.fields["deaths_count"] = Found(value, conf, [self.ev(i, j)], "pattern")

    def count(self) -> None:
        counts: list[tuple[int, float, int, int, str]] = []  # value, confidence, span, noun
        nouns = [
            i
            for i, t in enumerate(self.tokens)
            if (t.text in PEOPLE or t.text in ANIMALS) and i not in self.bite_animals
        ]
        for i in range(len(self.tokens)):
            num = self.number_at(i)
            if not num:
                continue
            value, last, digits = num
            # "block 3", "Ifo 2 camp" - but not "wanafunzi 25 shule ya ..."
            if self.word(i - 1) in PLACE_HEADS or (self.word(last + 1) in PLACE_HEADS and i - 1 not in nouns):
                continue
            near = [k for k in nouns if self.same_clause(i, k) and (last < k <= last + 2 or i - 2 <= k < i)]
            if near:
                k = min(near, key=lambda k: abs(k - i))
                counts.append((value, EXACT if digits else ALIAS, min(i, k), max(last, k), self.word(k)))
            elif self.word(last + 1) in SICK_WORDS:  # "5 sick, 2 dead"
                counts.append((value, PATTERN, i, last + 1, "people"))
            else:
                continue
            self.used.update(range(i, last + 1))
        if counts:
            counted = {k for c in counts for k in range(c[2], c[3] + 1)}
            # "my wife and two daughters": the people named one by one are added to the counted ones
            for i, t in enumerate(self.tokens):
                if i not in counted and self._one_person(i) and any(self.same_clause(i, c[2]) for c in counts):
                    counts.append((1, LIKELY, max(0, i - 1), i, t.text))
            general = [c for c in counts if c[4] in GENERAL_PEOPLE and self.word(c[3] - 1) not in AGE_WORDS]
            # a total ("about 11 persons") already includes the groups named next to it ("one child ...")
            total = max(c[0] for c in general) if general else sum(c[0] for c in counts)
            conf = counts[0][1] if len(counts) == 1 else LIKELY
            # "4 women and their babies": more people than the number says - ask
            for c in counts:
                k = c[3] + 1
                if self.word(k) in {"and", "na", "plus"}:
                    k += 1 + (self.word(k + 1) in {"their", "wao", "zao", "wake", "zake", "all"})
                    if self.word(k) in PEOPLE and k not in counted and not self._one_person(k):
                        conf = WEAK
                        self.notes.append("a group named without a number: ask how many in total")
            self.fields["affected_count"] = Found(total, conf, [self.ev(c[2], c[3]) for c in counts], "pattern")
            return
        if any(t.text in VAGUE for t in self.tokens):
            self.vague_count = True
            self.notes.append("count described as many / several: ask for a number")
            return
        if not ({"symptoms", "animal_exposure"} & self.fields.keys()):
            return
        # "my child has fever", "mtoto wangu ana homa", "a woman is bleeding", "nina homa": one person
        # animals that died are not the sick ones: "kuku wamekufa na sasa yeye ana homa"
        plural = [
            i
            for i, t in enumerate(self.tokens)
            if (t.text in PEOPLE or t.text in ANIMALS)
            and t.text not in SINGULAR_PEOPLE
            and i not in self.bite_animals
            and i not in self.dead_animals
        ]
        if plural:
            return
        ones = [i for i in range(len(self.tokens)) if self._one_person(i)]
        if len(ones) == 1:
            self.fields["affected_count"] = Found(1, LIKELY, [self.ev(max(0, ones[0] - 1), ones[0])], "pattern")
        elif not ones and any(t.text in FIRST_PERSON_SINGULAR | THIRD_PERSON for t in self.tokens):
            k = next(i for i, t in enumerate(self.tokens) if t.text in FIRST_PERSON_SINGULAR | THIRD_PERSON)
            self.fields["affected_count"] = Found(1, FUZZY, [self.ev(k)], "pattern")

    def _one_person(self, i: int) -> bool:
        """A single sick person named at token i: "my son", "a woman", "mtoto" (Kiswahili, no article).
        Not one who died ("my father died": a death, counted there)."""
        w = self.word(i)
        if w not in SINGULAR_PEOPLE or i in self.used:
            return False
        if any(self.word(k) in DEATH for k in (i + 1, i + 2)):
            return False
        # "the old man": one adjective may come between
        between = self.word(i - 1)
        before = self.word(i - 1) in POSSESSIVE or (
            self.word(i - 2) in POSSESSIVE and between not in NEGATIONS and between not in {"and", "na", "of"}
        )
        return before or self.word(i + 1) in POSSESSIVE or w in SW_SINGULAR

    def onset(self) -> None:
        candidates: list[tuple[date, float, Evidence]] = []
        for m in _DATE.finditer(self.text):
            d, mo, y = int(m.group(1)), int(m.group(2)), m.group(3)
            year = (2000 + int(y) if len(y) == 2 else int(y)) if y else self.today.year
            try:
                when = date(year, mo, d)
            except ValueError:
                continue
            if not y and when > self.today:
                when = when.replace(year=year - 1)
            candidates.append((when, EXACT if y else PATTERN, Evidence(m.group(0), m.start(), m.end())))
        for i, t in enumerate(self.tokens):
            w = t.text
            # "2 children died this morning", "sheep found dead ... this morning": the deaths, not the first symptoms
            if any(self.word(k) in DEATH and self.same_clause(i, k) for k in range(i - 3, i)) or self.death_only_clause(
                i
            ):
                continue
            if (
                w in TODAY
                or (w == "this" and self.word(i + 1) == "morning")
                or (w == "asubuhi" and self.word(i + 1) in {"hii", "ya"})
            ):
                candidates.append((self.today, ALIAS, self.ev(i, i + (1 if w in {"this", "asubuhi"} else 0))))
            elif w in YESTERDAY or (w == "last" and self.word(i + 1) == "night"):
                candidates.append((self.today - timedelta(days=1), ALIAS, self.ev(i, i + (w == "last"))))
            elif w in DAY_BEFORE or (w == "day" and self.word(i + 1) == "before" and self.word(i + 2) == "yesterday"):
                candidates.append((self.today - timedelta(days=2), PATTERN, self.ev(i, i + (2 if w == "day" else 0))))
            elif w in WEEKDAYS:
                back = (self.today.weekday() - WEEKDAYS[w]) % 7
                candidates.append((self.today - timedelta(days=back), LIKELY if back else WEAK, self.ev(i)))
            elif w in DAYS or w in WEEKS:
                unit = 7 if w in WEEKS else 1
                num = self.number_at(i - 1) or self.number_at(i + 1)
                if num is None and self.word(i - 1) in {"a", "one"}:
                    num = (1, i - 1, False)
                if num is None and self.word(i + 1) in {"iliyopita", "moja"} and unit == 7:
                    num = (1, i + 1, False)
                if num is None and self.word(i - 1) == "last" and unit == 7:
                    num = (1, i - 1, False)
                if num is None:
                    continue
                value, last, _ = num
                lo, hi = min(i, last, i - 1 if self.word(i - 1) in {"a", "one", "last"} else i), max(i, last)
                if self.word(lo - 1) in WITHIN:
                    continue
                stated = self.word(lo - 1) in SINCE or self.word(hi + 1) in AGO or self.word(hi + 2) in AGO
                conf = WEAK if unit == 7 else (PATTERN if stated else FUZZY)
                if value > 400:
                    continue
                self.used.update(range(lo, hi + 1))
                candidates.append((self.today - timedelta(days=value * unit), conf, self.ev(lo, hi)))
        candidates = [
            c
            for c in candidates
            if self.today - timedelta(days=365) <= c[0] <= self.today and not self.in_travel(c[2].start)
        ]
        if candidates:
            when, conf, ev = min(candidates, key=lambda c: (c[0], -c[1]))
            self.fields["onset_date"] = Found(when.isoformat(), conf, [ev], "pattern")

    def age(self) -> None:
        bands: list[tuple[str, float, Evidence]] = []
        for i, t in enumerate(self.tokens):
            if t.text in YEARS | MONTHS and i not in self.used:
                months = t.text in MONTHS
                num = self.number_at(i + 1) if t.text in {"miezi", "mwezi"} else self.number_at(i - 1)
                if num is None:
                    continue
                value, last, _ = num
                lo, hi = min(i, last), max(i, last)
                self.used.update(range(lo, hi + 1))
                if months and any(self.word(k) in PREGNANT for k in range(lo - 3, hi + 3)):
                    continue  # "pregnant 7 months"
                bands.append((_band(value / 12 if months else value), EXACT, self.ev(lo, hi)))
            elif t.text == "miaka":
                num = self.number_at(i + 1)
                if num:
                    value, last, _ = num
                    self.used.update(range(i, last + 1))
                    bands.append((_band(value), EXACT, self.ev(i, last)))
        if not bands:
            infant = [i for i, t in enumerate(self.tokens) if t.text in INFANT]
            adult = [
                i
                for i, t in enumerate(self.tokens)
                if t.text in ADULT or (t.text == "watu" and self.word(i + 1) == "wazima")
            ]
            child = [i for i, t in enumerate(self.tokens) if t.text in CHILD and self.word(i + 1) not in INFANT]
            others = [
                i
                for i, t in enumerate(self.tokens)
                if t.text in PEOPLE and t.text not in INFANT and i not in child and self.word(i + 1) not in INFANT
            ]
            if infant and not adult and not child and not others:
                bands = [("Under 1", LIKELY, self.ev(infant[0]))]
            elif adult and not infant and not child:
                bands = [("15+ years", FUZZY, self.ev(adult[0]))]
        if bands and len({b[0] for b in bands}) == 1:
            self.fields["age_group"] = Found(bands[0][0], min(b[1] for b in bands), [b[2] for b in bands], "pattern")

    def exposure(self) -> None:
        for i, t in enumerate(self.tokens):
            if t.text in BITE:
                passive = t.text in PASSIVE_BITE or t.text.endswith("wa")
                side = range(i + 1, i + 5) if passive else range(i - 1, i - 5, -1)
                animals = [k for k in side if self.word(k) in ANIMALS and self.same_clause(i, k)]
                if animals:
                    biter = self.word(animals[0]).rstrip("s")
                    self.bite_animals.update(k for k, w in enumerate(self.tokens) if w.text.rstrip("s") == biter)
                    lo, hi = min(i, animals[0]), max(i, animals[0])
                    self.fields["animal_exposure"] = Found("Bite or scratch", PATTERN, [self.ev(lo, hi)], "pattern")
                    return
        for i, t in enumerate(self.tokens):
            if t.text in CONTACT:
                window = [k for k in range(i - CONTACT_WINDOW, i + CONTACT_WINDOW + 1) if self.same_clause(i, k)]
                animal = [k for k in window if self.word(k) in ANIMALS]
                sick = [k for k in window if self.word(k) in SICK_OR_DEAD]
                if animal and sick:
                    lo, hi = min(i, *animal, *sick), max(i, *animal, *sick)
                    self.fields["animal_exposure"] = Found(
                        "Handled sick or dead animal", LIKELY, [self.ev(lo, hi)], "pattern"
                    )
                    return

    def places(self) -> None:
        self._admin_areas()
        self._place_name()

    def _admin_areas(self) -> None:
        def matches(records):
            out = []
            for r in records:
                for name in [r["label"], *(r.get("aliases") or [])]:
                    phrase = words(name)
                    if not phrase:
                        continue
                    for i, j, exact in self.find(phrase, fuzzy=True):
                        if self.tokens[i].segment not in self.travel:
                            out.append((r, i, j, exact))
            return out

        sub = matches(self.vocab.sub_counties)
        reg = matches(self.vocab.regions)
        for _, i, j, _ in sub + reg:
            self.used.update(range(i, j + 1))
            self.area_tokens.update(range(i, j + 1))
        regions = {r["id"] for r, *_ in reg}
        region_label = {r["id"]: r["label"] for r in self.vocab.regions}
        label_count: dict[str, int] = {}
        for s in self.vocab.sub_counties:
            label_count[symptom_key(s["label"])] = label_count.get(symptom_key(s["label"]), 0) + 1

        if len(regions) == 1:
            r, i, j, exact = reg[0]
            self.fields["region"] = Found(r["id"], EXACT if exact else FUZZY, [self.ev(i, j)], "vocabulary")
        elif len(regions) > 1:
            r, i, j, _ = reg[0]
            self.fields["region"] = Found(r["id"], CONFLICT, [self.ev(i, j)], "vocabulary")
            self.notes.append("more than one region named: ask which")

        subs = {s["id"]: (s, i, j, exact) for s, i, j, exact in sub}
        if len(subs) != 1:
            if len(subs) > 1:
                self.notes.append("more than one sub-county named: ask which")
            return
        s, i, j, exact = next(iter(subs.values()))
        conf = EXACT if exact else FUZZY
        if label_count.get(symptom_key(s["label"]), 0) > 1:
            conf = CONFLICT  # the same name in two regions
        same_as_region = symptom_key(region_label.get(s["region"], "")) == symptom_key(s["label"])
        if same_as_region:
            conf = min(conf, WEAK)  # "Dadaab": the region or its sub-county of the same name?
        region = self.fields.get("region")
        if region and region.value != s["region"]:
            region.confidence = min(region.confidence, CONFLICT)
            conf = min(conf, CONFLICT)
            self.notes.append("the sub-county named is not in the region named")
        self.fields["sub_county"] = Found(s["id"], conf, [self.ev(i, j)], "vocabulary")
        if not region:
            self.fields["region"] = Found(
                s["region"], conf if not same_as_region else EXACT, [self.ev(i, j)], "vocabulary"
            )

    def _place_name(self) -> None:
        """A village, camp, block or landmark: '<name> camp', 'block 4', 'kijiji cha Bura', 'in Hagadera'."""
        phrases: list[tuple[int, int, float]] = []
        n = len(self.tokens)

        def free(k):
            return (
                0 <= k < n
                and k not in self.used
                and self.word(k) not in STOPWORDS
                and self.word(k) not in NEGATIONS
                and self.tokens[k].segment not in self.travel
            )

        def free_or_area(k):  # "Liboi market": a sub-county name is part of the landmark
            return free(k) or (k in self.area_tokens and self.word(k) not in STOPWORDS)

        for i, t in enumerate(self.tokens):
            if t.text not in PLACE_HEADS or i in self.used:
                continue
            lo = hi = i
            if t.text in PLACE_AFTER or self.word(i + 1) in PLACE_LINKS:
                k = i + 1 + (self.word(i + 1) in PLACE_LINKS)
                if (free(k) or self.word(k).isdigit() or len(self.word(k)) == 1) and self.same_segment(i, k):
                    hi = k
                    nxt = k + 1
                    if self.same_segment(k, nxt) and (
                        (free(nxt) and self.tokens[nxt].capital) or self.word(nxt).isdigit()
                    ):
                        hi = nxt
            if hi == i:
                k = i - 1
                # "Ifo 2 camp": a number may follow the name
                while (
                    k >= 0
                    and i - k <= 3
                    and self.same_segment(i, k)
                    and (free_or_area(k) or (self.word(k).isdigit() and free_or_area(k - 1)))
                ):
                    lo = k
                    k -= 1
                if self.word(i + 1).isdigit() and i + 1 not in self.blocked and self.same_segment(i, i + 1):
                    hi = i + 1
            if lo == hi:
                continue
            phrases.append((lo, hi, LIKELY))
        for i, t in enumerate(self.tokens):
            if t.text not in PREPOSITIONS:
                continue
            k = i + 1 + (self.word(i + 1) in {"the", "na"})
            if not (free(k) and self.tokens[k].capital) or any(lo <= k <= hi for lo, hi, _ in phrases):
                continue
            hi = k
            while (
                hi + 1 < n
                and hi - k < 2
                and self.same_segment(hi, hi + 1)
                and ((free(hi + 1) and self.tokens[hi + 1].capital) or self.word(hi + 1).isdigit())
            ):
                hi += 1
            phrases.append((k, hi, AUTOFILL_THRESHOLD))
        if not phrases:
            return
        phrases.sort()
        chosen = phrases[:2]
        for lo, hi, _ in chosen:
            self.used.update(range(lo, hi + 1))
        name = ", ".join(self.text[self.tokens[lo].start : self.tokens[hi].end] for lo, hi, _ in chosen)
        self.fields["location_name"] = Found(
            name[:140], min(c for *_, c in chosen), [self.ev(lo, hi) for lo, hi, _ in chosen], "pattern"
        )

    def category(self) -> None:
        if (
            not {"symptoms", "affected_count", "deaths_count", "animal_exposure"} & self.fields.keys()
            and not self.animal_deaths
        ):
            return
        # "hakuna mtu mgonjwa" (nobody is sick) names people who are not affected
        people = [
            i
            for i, t in enumerate(self.tokens)
            if (t.text in PEOPLE or t.text in FIRST_PERSON or t.text in THIRD_PERSON) and not self.negated_at(i)
        ]
        animals = [i for i, t in enumerate(self.tokens) if t.text in ANIMALS and i not in self.bite_animals]
        nouns = [i for i in people if self.word(i) in PEOPLE or self.word(i) in THIRD_PERSON]
        # "we have 5 sick cows": the reporter, not a sick person
        if nouns and animals:
            value, ev = "All Disease", [self.ev(nouns[0]), self.ev(animals[0])]
        elif animals:
            value, ev = "Animal Disease", [self.ev(animals[0])]
        elif people:
            value, ev = "Human Disease", [self.ev(people[0])]
        else:
            return
        conf = PATTERN if (nouns or animals) else FUZZY
        self.fields["category"] = Found(value, conf, ev, "pattern")

    def sex(self) -> None:
        kin = lambda i, words: self.tokens[i].text in words and self.word(i - 1) in POSSESSIVE
        male = [i for i, t in enumerate(self.tokens) if t.text in MALE or kin(i, KIN_MALE)]
        female = [i for i, t in enumerate(self.tokens) if t.text in FEMALE or kin(i, KIN_FEMALE)]
        # "4 women and their babies": the babies' sex is not said
        unknown = any(t.text in NEUTRAL_PEOPLE for t in self.tokens) and not (male and female)
        if male and female:
            self.fields["sex"] = Found("Mixed", LIKELY, [self.ev(male[0]), self.ev(female[0])], "pattern")
        elif male or female:
            k = (male or female)[0]
            self.fields["sex"] = Found(
                "Male" if male else "Female", WEAK if unknown else FUZZY, [self.ev(k)], "pattern"
            )

    def danger_signs(self) -> list[str]:
        out: list[str] = []
        deaths = self.fields.get("deaths_count")
        if (deaths and deaths.value) or self.vague_deaths:
            out.append("deaths")
        if self.animal_deaths:
            out.append("animal deaths")
        for key in getattr(self, "symptom_keys", set()):
            if key in DANGER_SYMPTOMS and DANGER_SYMPTOMS[key] not in out:
                out.append(DANGER_SYMPTOMS[key])
        count = self.fields.get("affected_count")
        if (count and count.value >= 5) or self.vague_count:
            out.append("cluster")
        if self.convulsions:
            out.append("convulsions")
        if self.people_sick and "symptoms" not in self.fields:
            out.append("people sick")
        if self.sudden:
            out.append("sudden onset")
        return out


def _band(years: float) -> str:
    if years < 1:
        return "Under 1"
    if years < 5:
        return "1-4 years"
    if years < 15:
        return "5-14 years"
    return "15+ years"
