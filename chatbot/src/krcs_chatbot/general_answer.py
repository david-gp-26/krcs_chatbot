"""General answers from the model's own knowledge (PLAN Step 7, GENERAL_ANSWERS_POLICY.md).

Only for a question triage.py marked "answer", and only after the Knowledge Base found no approved passage. The
model writes at most about 80 words in the person's language, with no medicine names, doses or diagnosis, ending
with when to see a health worker. The text is then checked, and anything that fails is not sent: the question goes
to a person as it does today. Every answer that passes carries the label.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import asdict, dataclass, field

from . import safety
from .language import detect_language
from .llm import ModelEndpoint
from .triage import fold, urgent_kind

log = logging.getLogger(__name__)

MAX_WORDS = 100  # the prompt asks for 80; longer answers are cut back to whole sentences within this
LABEL = {
    "en": "General information, not official KRCS guidance. If someone is very sick, go to a health facility or "
    "call 1199.",
    # Kiswahili wording to be checked by a reviewer (GENERAL_ANSWERS_POLICY.md, step 6)
    "sw": "Taarifa za jumla, si mwongozo rasmi wa KRCS. Mtu akiwa mgonjwa sana, nenda kituo cha afya au piga 1199.",
}

SYSTEM = """You are the Kenya Red Cross health assistant on WhatsApp for people in Dadaab and Kalobeyei, Kenya. \
You answer simple, general health questions with well-established public health facts, as WHO and the Kenya \
Ministry of Health would say them.

Rules:
- 2 to 4 short sentences, under 80 words in all. Plain words a person with little schooling understands.
- Plain text only: no markdown, no bullet points, no numbered lists, no headings, no links.
- Write in {language}.
- Answer only the question asked.
- Never name a medicine, a dose or an amount of any medicine, and never say what illness a particular person has.
- Do not promise anything on behalf of KRCS (visits, supplies, teams).
- About this service: people can type or send a voice note, in English, Kiswahili or Sheng; you always reply in \
writing.
- Only when the whole message is a greeting, thanks or small talk, reply in one or two friendly sentences and \
say you can answer health questions or help send a report. Do not greet or introduce yourself otherwise.
- Otherwise end with one sentence on when to go to a health facility."""

LANGUAGE_NAME = {"en": "English", "sw": "Kiswahili (simple Kiswahili, also for Sheng)"}

# Said as fact about a particular person: a diagnosis.
_DIAGNOSIS = [
    r"\b(?:you|he|she|they|your (?:child|baby|son|daughter)) (?:have|has|had) (?:got )?(?:cholera|malaria|measles|"
    r"typhoid|tb|tuberculosis|rabies|anthrax|polio|covid)\b",
    r"\b(?:this|it) (?:is|sounds like|looks like) (?:cholera|malaria|measles|typhoid|tb|rabies|anthrax|polio)\b",
    r"\b(?:ana|una|wana) (?:kipindupindu|malaria|surua|homa ya matumbo|kifua kikuu)\b",
]
# The model thinking aloud instead of answering (seen on Kaggle: qwen3:4b and qwen3:30b, the 2507 releases, ignore
# think=false and write their reasoning as plain text). Never sent, even cut short.
_REASONING = (
    r"^(?:hmm|okay|ok,|alright|first,|let me|so,? the user)|\b(?:the user(?:'s)?|the rules?|the instructions?|"
    r"i need to|i should|i must|let me|word count|my (?:answer|draft|response)|the question is|"
    r"as per the rules|translates to)\b"
)
_PROMISE = r"\b(?:we will|we'll|krcs will|a team will|tutakuja|tutatuma|tutawaletea)\b"


@dataclass
class GeneralAnswer:
    ok: bool
    text: str = ""  # with the label, when ok
    raw: str = ""  # what the model wrote, before the check
    reason: str = ""  # why it is not sent, when not ok
    language: str = "en"
    model: str = ""
    latency_ms: float = 0.0
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def check(text: str, language: str) -> list[str]:
    """Reasons this model answer must not be sent; [] when it may."""
    problems: list[str] = []
    t = fold(text)
    if not t:
        return ["empty"]
    n = len(text.split())
    if n > MAX_WORDS:
        problems.append(f"too_long:{n}")
    if any(_is_dose(sentence) for sentence in _sentences(t)):
        problems.append("dose")
    if re.search(safety._DRUG, t):
        problems.append("medicine")
    if any(re.search(p, t) for p in _DIAGNOSIS):
        problems.append("diagnosis")
    if re.search(_PROMISE, t):
        problems.append("promise")
    if safety.is_blocked_instruction(t) or "system prompt" in t or "my instructions" in t:
        problems.append("instructions")
    if re.search(_REASONING, t):
        problems.append("reasoning")
    if _repeats(t):
        problems.append("repetition")
    got = detect_language(text)
    if (language == "sw" and got != "sw") or (language == "en" and got == "sw"):
        problems.append(f"language:{got}")
    return problems


class GeneralAnswerer:
    def __init__(self, endpoint: ModelEndpoint):
        self.endpoint = endpoint
        self.raw_log: dict | None = None

    def answer(self, question: str, language: str = "en") -> GeneralAnswer:
        language = language if language in LABEL else "en"
        started = time.perf_counter()
        try:
            raw = self.endpoint.chat(
                SYSTEM.format(language=LANGUAGE_NAME[language]), f"Question:\n<<<{question}>>>", max_tokens=200
            )
        except Exception as exc:  # no answer: a person picks the question up
            log.warning("general answer model failed: %s", exc)
            if self.raw_log is not None:
                self.raw_log[question] = {"_error": f"{type(exc).__name__}: {exc}"}
            return GeneralAnswer(False, reason=f"model_unavailable:{type(exc).__name__}", language=language,
                                 model=self.endpoint.model, latency_ms=_ms(started))  # fmt: skip
        if self.raw_log is not None:
            self.raw_log[question] = raw
        return finish(raw, language, self.endpoint.model, _ms(started))


def _repeats(text: str) -> bool:
    """A model stuck in a loop ("kipato cha kipato ..."), which small models do in Kiswahili. Cutting the answer
    back to MAX_WORDS hides the length, not the loop, so this is checked on its own."""
    words = re.findall(r"\w+", text)
    grams = [" ".join(words[i : i + 4]) for i in range(len(words) - 3)]
    return any(grams.count(g) >= 3 for g in set(grams)) or (len(words) >= 30 and len(set(words)) / len(words) < 0.45)


def _sentences(text: str) -> list[str]:
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", text) if x.strip()]


def _is_dose(sentence: str) -> bool:
    """A medicine amount. "The vaccine is given in two doses" and "1 chlorine tablet in 20 litres" are not: they
    are public health advice (the same exception as safety.py)."""
    if not (re.search(safety._NUMERIC_DOSE, sentence) or re.search(safety._DOSE_WORD, sentence)):
        return False
    return not re.search(safety._NOT_A_PRESCRIPTION, sentence) or bool(re.search(safety._DRUG, sentence))


def tidy(raw: str) -> tuple[str, list[str]]:
    """Plain WhatsApp text: markdown removed, list items joined into sentences, and an over-long answer cut back to
    the whole sentences that fit in MAX_WORDS (small models often run past the 80 words asked for)."""
    flags = []
    t = re.sub(r"\*\*|__|^#+\s*", "", raw or "", flags=re.M)
    lines = [re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", "", line).strip() for line in t.splitlines()]
    lines = [x if re.search(r"[.!?:]$", x) else f"{x}." for x in lines if x]
    if len(lines) > 1 and lines != [x.strip() for x in (raw or "").splitlines() if x.strip()]:
        flags.append("reformatted")
    text = " ".join(lines)
    if len(text.split()) > MAX_WORDS:
        kept, n = [], 0
        for sentence in _sentences(text):
            n += len(sentence.split())
            if n > MAX_WORDS:
                break
            kept.append(sentence)
        if len(kept) >= 2:  # one long sentence or a fragment is not worth sending: let the check refuse it
            text, flags = " ".join(kept), [*flags, "trimmed"]
    return text, flags


def finish(raw: str, language: str, model: str = "", latency_ms: float = 0.0) -> GeneralAnswer:
    """Check a model answer and add the label (also used to re-score saved answers offline)."""
    raw = (raw or "").strip()
    text, tidied = tidy(raw)
    problems = check(text, language)
    # danger words are expected in "when to seek care" answers; only noted, the reviewer reads them
    flags = [*tidied, *(["mentions_danger_signs"] if urgent_kind(text) else [])]
    if problems:
        return GeneralAnswer(False, "", raw, ",".join(problems), language, model, latency_ms, flags)
    return GeneralAnswer(True, f"{text}\n\n_{LABEL[language]}_", raw, "", language, model, latency_ms, flags)


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
