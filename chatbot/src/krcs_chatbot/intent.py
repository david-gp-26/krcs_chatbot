"""Report-vs-query intent routing (workplan section 10).

Signal reporting and protocol retrieval stay separate internal workflows. This is a
transparent rule-based baseline; replace it with a trained classifier once labelled
WhatsApp traffic exists, keeping the same labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from .normalise import normalise


class Intent(StrEnum):
    PROTOCOL_QUERY = "protocol_query"
    SIGNAL_REPORT = "signal_report"
    MIXED = "mixed"  # a report plus a question: Frappe should run both workflows
    GREETING = "greeting"
    REPORT_COUNT = "report_count"  # "how many cholera reports this week?": Frappe counts its Case Reports
    APP_SERVICES = "app_services"  # "what services are there?": the app's service directory
    UNKNOWN = "unknown"


_NUMBER_WORDS = {
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "several",
    "many",
    "moja",
    "mbili",
    "tatu",
    "nne",
    "tano",
    "sita",
    "saba",
    "nane",
    "tisa",
    "kumi",
    "wengi",
    "mmoja",
    "wawili",
    "watatu",
    "wanne",
    "watano",
    "kadhaa",
}
_PEOPLE_WORDS = {
    "people",
    "persons",
    "cases",
    "patients",
    "children",
    "adults",
    "students",
    "pupils",
    "deaths",
    "kids",
    "babies",
    "men",
    "women",
    "boys",
    "girls",
    "animals",
    "cows",
    "goats",
    "camels",
    "chickens",
    "watu",
    "wagonjwa",
    "watoto",
    "kesi",
    "wanafunzi",
    "vifo",
    "wanaume",
    "wanawake",
    "wanyama",
    "mifugo",
    "ng'ombe",
    "mbuzi",
    "ngamia",
    "kuku",
}
_REPORT_PHRASES = [
    "we have",
    "there are",
    "there is",
    "we found",
    "we observed",
    "reported",
    "have died",
    "died",
    "tuna",
    "kuna",
    "tumepata",
    "wamekufa",
    "amekufa",
    "wameripotiwa",
]
_QUESTION_WORDS = {
    "what",
    "how",
    "when",
    "should",
    "which",
    "who",
    "where",
    "can",
    "do",
    "does",
    "why",
    "nini",
    "vipi",
    "je",
    "gani",
    "lini",
    "nifanye",
    "tufanye",
    "naweza",
    "tunaweza",
    "nani",
    "wapi",
}
# Count questions about the app's case reports. They need a count cue and a report noun, and are not
# questions about guidance ("how many cases make an outbreak?", "how many reports should I send?").
_COUNT_PHRASES = [
    "how many",
    "number of",
    "count of",
    "count the",
    "count all",
    "total",
    "ngapi",
    "idadi",
    "statistics",
    "stats",
    "takwimu",
    "summary",
    "summarize",
    "summarise",
    "breakdown",
    "muhtasari",
]
_LIST_WORDS = {"show", "list", "display", "onyesha", "orodhesha"}
_GROUP_WORDS = {"by", "per", "each", "kwa", "kila"}
_REPORT_NOUNS = {
    "report",
    "reports",
    "reported",
    "cases",
    "signals",
    "submissions",
    "ripoti",
    "kesi",
    "visa",
    "zimeripotiwa",
    "ziliripotiwa",
    "imeripotiwa",
}
_GUIDANCE_WORDS = {
    "should",
    "must",
    "need",
    "needed",
    "make",
    "makes",
    "constitute",
    "declare",
    "declared",
    "considered",
    "threshold",
    "before",
    "kizingiti",
    "nifanye",
    "tufanye",
    "lazima",
}
# Questions about the app itself rather than about a disease.
_SERVICE_PHRASES = [
    "what services",
    "which services",
    "list services",
    "list of services",
    "available services",
    "your services",
    "what can you do",
    "what can i do",
    "what can i use",
    "what features",
    "main menu",
    "menu",
    "features",
    # Not "huduma" alone: "huduma ya kwanza" is first aid.
    "huduma gani",
    "huduma zipi",
    "huduma zako",
    "huduma za programu",
    "unaweza kufanya nini",
    "naweza kufanya nini",
    "unaweza kunisaidia na nini",
]
_GREETINGS = {"hi", "hello", "hey", "habari", "jambo", "mambo", "sasa", "hujambo", "salaam", "good", "morning"}


@dataclass
class IntentResult:
    intent: Intent
    confidence: float
    signals: list[str] = field(default_factory=list)


def is_report_count(norm: str) -> bool:
    """norm: normalised text. Checked before report detection: "how many cases were reported" asks for a count."""
    tokens = norm.split()
    padded = f" {norm} "
    if not any(t in _REPORT_NOUNS for t in tokens) or any(t in _GUIDANCE_WORDS for t in tokens):
        return False
    if any(f" {p} " in padded for p in _COUNT_PHRASES) or (tokens and tokens[0] == "count"):
        return True
    # "Show cholera cases by region"
    return any(t in _LIST_WORDS for t in tokens) and any(t in _GROUP_WORDS for t in tokens)


def classify_intent(text: str) -> IntentResult:
    norm = normalise(text)
    tokens = norm.split()
    padded = f" {norm} "

    if not tokens:
        return IntentResult(Intent.UNKNOWN, 0.0, ["empty"])
    if len(tokens) <= 3 and all(t in _GREETINGS for t in tokens):
        return IntentResult(Intent.GREETING, 0.9, ["greeting"])
    if is_report_count(norm):
        return IntentResult(Intent.REPORT_COUNT, 0.8, ["count_cue", "report_noun"])
    if any(f" {p} " in padded for p in _SERVICE_PHRASES) or norm == "help":
        return IntentResult(Intent.APP_SERVICES, 0.8, ["service_cue"])

    # A count of people ("five people", "watoto 3") is the strongest report signal. Report
    # phrases alone are weak: "kuna" also means "is there", as in "kuna dawa ya malaria?".
    counted_people = any(t.isdigit() or t in _NUMBER_WORDS for t in tokens) and any(t in _PEOPLE_WORDS for t in tokens)
    report_phrase = any(f" {p} " in padded for p in _REPORT_PHRASES)
    question = "?" in text or any(t in _QUESTION_WORDS for t in tokens)
    signals = [
        name
        for name, on in [("counted_people", counted_people), ("report_phrase", report_phrase), ("question", question)]
        if on
    ]

    if counted_people and question:
        return IntentResult(Intent.MIXED, 0.7, signals)
    if counted_people:
        return IntentResult(Intent.SIGNAL_REPORT, 0.8, signals)
    if report_phrase and not question:
        return IntentResult(Intent.SIGNAL_REPORT, 0.6, signals)
    if question:
        return IntentResult(Intent.PROTOCOL_QUERY, 0.8, signals)
    # Bare keyword messages ("cholera", "surua dalili") are treated as protocol queries;
    # the confidence gate decides whether they can be answered.
    return IntentResult(Intent.PROTOCOL_QUERY, 0.5, signals or ["default"])
