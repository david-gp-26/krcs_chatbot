"""Model-assisted extraction (PLAN 4a): a small open model (Gemma or Qwen) reads the message as well as the rules.

The rules in extraction.py stay the base and the fallback. The model is asked for the same Case Report fields,
each with the exact words of the message it took the value from. A value is kept only when:

- the quoted words are in the message (nothing the reporter did not say), and
- the value is one Frappe allows (a Symptom / Region / Sub County id from the caller's vocabulary, or one of the
  fixed options for category, age group, sex and animal exposure; counts 0-10000; dates in the last 60 days).

Merging, per field:
- rules filled it in and the model agrees, or the model said nothing: the rules' value stands.
- rules filled it in and the model gives a different grounded value: the rules' value is kept but no longer filled
  in (confidence CONFLICT), so the reporter is asked. A wrong autofill costs more than one extra question.
- rules found it but were unsure (not filled in) and the model gives the same value: filled in (MODEL). Counts
  are left as the rules had them: an unsure count is usually a range ("3 or 4") and is meant to be asked.
- rules did not fill it in: the model's grounded value is filled in (confidence MODEL), method "model".
- region and sub-county: only when the quote names that region or sub-county; a camp or landmark (Ifo, Kakuma)
  is a place name, not an area. A place name that is itself a region or sub-county is dropped.
- symptoms: a model symptom is added only when its quote holds one of that symptom's own words in the lexicon
  (or its name), and those words are not already a symptom the rules found ("bloody diarrhoea" is Bloody Stool,
  not Diarrhea too). Other grounded model symptoms ("losing weight" as Fatigue, "kipindupindu" as Diarrhea) are
  only suggested, in the notes, and not filled in; a danger sign they point to is still raised.

The model never writes advice or a reply; it only fills the same fields. Any error, timeout or unusable answer
returns the rules' extraction unchanged, with a note. Talks to any OpenAI-compatible server (vLLM,
llama.cpp server) or to Ollama's own API (api="ollama", thinking turned off), with JSON-schema output.
"""

from __future__ import annotations

import difflib
import json
import logging
import re
import time
from dataclasses import replace
from datetime import date, timedelta

import httpx

from .extraction import (
    AUTOFILL_THRESHOLD,
    CONFLICT,
    DANGER_SYMPTOMS,
    Evidence,
    Extraction,
    Extractor,
    Found,
    Vocabulary,
    symptom_key,
    words,
)
from .llm import claude_chat

log = logging.getLogger(__name__)

MODEL = 0.80  # a grounded model value: filled in (>= AUTOFILL_THRESHOLD), below the rules' exact matches
CATEGORIES = ("Human Disease", "Animal Disease", "All Disease")
AGE_GROUPS = ("Under 1", "1-4 years", "5-14 years", "15+ years")
SEXES = ("Male", "Female", "Mixed")
EXPOSURES = ("Bite or scratch", "Handled sick or dead animal", "Ate or drank animal product")
MAX_COUNT = 10000
MAX_AGE_DAYS = 60
# words that say an age; "watoto" / "children" alone do not say which age group
AGE_WORDS = {
    "year", "years", "yr", "yrs", "month", "months", "week", "weeks", "old", "baby", "babies", "infant", "infants",
    "newborn", "newborns", "adult", "adults", "elderly", "teen", "teenage", "teenager", "miaka", "mwaka", "miezi",
    "mwezi", "wiki", "mchanga", "wachanga", "mzee", "wazee", "mzima", "wazima",
}  # fmt: skip
AGREE_FIELDS = (
    "category", "age_group", "sex", "animal_exposure", "onset_date", "region", "sub_county", "location_name",
)  # fmt: skip

SYSTEM = """You read disease surveillance reports sent by community members and staff in Dadaab and Kalobeyei, \
Kenya, in English, Kiswahili, Sheng or a mix. Fill in only what the message says. For every value, "quote" must be \
the exact words copied from the message that say it. If the message does not say something, use null. Never guess, \
never give advice. Answer with JSON only."""


def _schema() -> dict:
    def field(value: dict) -> dict:
        return {
            "type": ["object", "null"],
            "properties": {"value": value, "quote": {"type": "string"}},
            "required": ["value", "quote"],
        }

    return {
        "type": "object",
        "properties": {
            "is_report": {"type": "boolean"},
            "symptoms": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}, "quote": {"type": "string"}},
                    "required": ["id", "quote"],
                },
            },
            "affected_count": field({"type": "integer"}),
            "deaths_count": field({"type": "integer"}),
            "animal_deaths": field({"type": "boolean"}),
            "category": field({"type": "string", "enum": list(CATEGORIES)}),
            "age_group": field({"type": "string", "enum": list(AGE_GROUPS)}),
            "sex": field({"type": "string", "enum": list(SEXES)}),
            "animal_exposure": field({"type": "string", "enum": list(EXPOSURES)}),
            "onset_date": field({"type": "string"}),
            "sub_county": field({"type": "string"}),
            "region": field({"type": "string"}),
            "location_name": field({"type": "string"}),
        },
        "required": ["is_report", "symptoms"],
    }


def _prompt(text: str, vocab: Vocabulary, today: date) -> str:
    symptoms = "; ".join(s["id"] for s in vocab.symptoms)
    regions = "; ".join(f'{r["id"]} = {r["label"]}' for r in vocab.regions)
    subs = "; ".join(f'{s["id"]} = {s["label"]} (in {s["region"]})' for s in vocab.sub_counties)
    return f"""Today is {today.isoformat()} ({today.strftime("%A")}).

Fields:
- is_report: true if the message reports sick people or animals, deaths or an unusual event; false for a question, \
thanks or chat.
- symptoms: each symptom the message names as present (not "no fever"), with "id" one of: {symptoms}. Only \
symptoms said in words: never one implied by a disease name (cholera, kipindupindu, rabies, anthrax) or by an event \
(a bite, a wedding meal). One phrase is one symptom: "bloody diarrhoea" is Bloody Stool only.
- affected_count: how many people or animals are sick, also from words ("three of them", "around 15", \
"watu kama kumi"); the corrected number if the message corrects itself; 1 when one person is described ("my \
uncle", "she"); null when not said.
- deaths_count: how many died. animal_deaths: true when animals died.
- category: Human Disease (people), Animal Disease (animals only), All Disease (both sick).
- age_group: Under 1, 1-4 years, 5-14 years, 15+ years, only when the age is said. sex: Male, Female or Mixed, \
only when said.
- animal_exposure: Bite or scratch, Handled sick or dead animal, Ate or drank animal product.
- onset_date: YYYY-MM-DD when it started, only when said.
- region: one of {regions}. sub_county: one of {subs}. Use the id, and only when the message names that region or \
sub-county itself: a camp, settlement or landmark (Ifo, Hagadera, Dagahaley, Kakuma, a market) is not a region or \
sub-county, leave both null.
- location_name: the village, camp, block or landmark named, below sub-county level, copied as written; never a \
region or sub-county name on its own.

Message:
<<<{text}>>>"""


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip(" .,;:!?\"'")


class ModelExtractor:
    """Rules + model. `client` is injectable for tests; otherwise one httpx client per extractor."""

    def __init__(
        self,
        rules: Extractor,
        url: str,
        model: str,
        timeout: float = 6.0,
        api_key: str = "",
        client: httpx.Client | None = None,
        api: str = "openai",
    ):
        self.rules = rules
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.api_key = api_key
        self.api = api  # "openai" (/chat/completions), "ollama" (/api/chat, thinking off) or "anthropic" (Claude)
        self.client = client or httpx.Client()
        self.name = f"rules-1.0+model:{model}"
        self.raw_log: dict | None = None  # set to {} to keep each raw model answer by message text (evaluation)

    def extract(self, text: str, vocabulary: Vocabulary, today: date, language: str | None = None) -> Extraction:
        base = self.rules.extract(text, vocabulary, today, language)
        started = time.perf_counter()
        try:
            raw = self._ask(text, vocabulary, today)
        except Exception as exc:  # noqa: BLE001 - any model failure means the rules answer alone
            log.warning("model extraction failed: %s", exc)
            if self.raw_log is not None:
                self.raw_log[text] = {"_error": f"{type(exc).__name__}: {exc}"}
            return replace(base, notes=[*base.notes, f"model unavailable: {type(exc).__name__}"])
        if self.raw_log is not None:
            self.raw_log[text] = raw
        merged = self._merge(base, raw, text, vocabulary, today)
        merged.latency_ms = base.latency_ms + (time.perf_counter() - started) * 1000
        return merged

    def _ask(self, text: str, vocab: Vocabulary, today: date) -> dict:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": _prompt(text, vocab, today)},
        ]
        if self.api == "anthropic":
            # Claude as a stand-in until the fine-tuned model is hosted
            content = claude_chat(
                self.client, self.url, self.model, self.api_key, self.timeout, SYSTEM, messages[1]["content"],
                _schema(), 1024,
            )  # fmt: skip
        elif self.api == "ollama":
            # Ollama's own API: the schema goes in `format`, and `think: false` stops Qwen3-style models
            # reasoning at length first (minutes on a CPU)
            body = {
                "model": self.model,
                "messages": messages,
                "format": _schema(),
                "stream": False,
                "think": False,
                "options": {"temperature": 0},
            }
            r = self.client.post(f"{self.url}/api/chat", json=body, headers=headers, timeout=self.timeout)
            r.raise_for_status()
            content = r.json()["message"]["content"]
        else:
            body = {
                "model": self.model,
                "temperature": 0,
                "messages": messages,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "case_report", "schema": _schema(), "strict": True},
                },
            }
            r = self.client.post(f"{self.url}/chat/completions", json=body, headers=headers, timeout=self.timeout)
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())  # some servers wrap it anyway
        out = json.loads(content)
        if not isinstance(out, dict):
            raise ValueError("model answer is not an object")
        return out

    # ---- grounding -------------------------------------------------------------------------------------------

    def _evidence(self, text: str, quote) -> Evidence | None:
        """Where the quoted words are in the message, or None when they are not (the value is then dropped)."""
        q = _norm(quote) if isinstance(quote, str) else ""
        if not q:
            return None
        flat, pos = [], []  # the message lower-cased with whitespace runs as one space, and each char's offset
        for k, ch in enumerate(text.lower()):
            if ch.isspace():
                if flat and flat[-1] == " ":
                    continue
                ch = " "
            flat.append(ch)
            pos.append(k)
        i = "".join(flat).find(q)
        if i < 0:
            return None
        start, end = pos[i], pos[i + len(q) - 1] + 1
        return Evidence(text[start:end], start, end)

    def _grounded(self, raw: dict, name: str, text: str, check) -> tuple[object, Evidence] | None:
        item = raw.get(name)
        if not isinstance(item, dict) or item.get("value") is None:
            return None
        ev = self._evidence(text, item.get("quote"))
        if ev is None:
            return None
        value = check(item["value"])
        return None if value is None else (value, ev)

    def _checks(self, vocab: Vocabulary, today: date) -> dict:
        def one_of(options):
            lookup = {o.casefold(): o for o in options}
            return lambda v: lookup.get(v.casefold()) if isinstance(v, str) else None

        def count(v):
            return v if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= MAX_COUNT else None

        def onset(v):
            try:
                d = date.fromisoformat(v)
            except (TypeError, ValueError):
                return None
            return d.isoformat() if today - timedelta(days=MAX_AGE_DAYS) <= d <= today else None

        def place(v):
            return v.strip() if isinstance(v, str) and 1 < len(v.strip()) <= 140 else None

        return {
            "affected_count": count,
            "deaths_count": count,
            "category": one_of(CATEGORIES),
            "age_group": one_of(AGE_GROUPS),
            "sex": one_of(SEXES),
            "animal_exposure": one_of(EXPOSURES),
            "onset_date": onset,
            "region": one_of([r["id"] for r in vocab.regions]),
            "sub_county": one_of([s["id"] for s in vocab.sub_counties]),
            "location_name": place,
        }

    # ---- merging ---------------------------------------------------------------------------------------------

    def _merge(self, base: Extraction, raw: dict, text: str, vocab: Vocabulary, today: date) -> Extraction:
        fields = dict(base.fields)
        notes = list(base.notes)
        danger = list(base.danger_signs)
        checks = self._checks(vocab, today)
        sub_region = {s["id"]: s["region"] for s in vocab.sub_counties}
        area_names = _area_names(vocab)

        for name, check in checks.items():
            got = self._grounded(raw, name, text, check)
            if got is None:
                continue
            value, ev = got
            if name == "location_name":
                if _norm(value) not in _norm(text):
                    continue  # a place name must be words of the message, not a paraphrase
                if _is_area(value, area_names):
                    continue  # "Fafi" (or "Lokichoggio") alone is the sub-county, not a place below it
            if name in ("region", "sub_county") and not _names_area(ev.text, value, area_names):
                continue  # a camp or landmark ("Ifo") is not an area; the quote must name the area itself
            if name == "age_group" and not (set(words(ev.text)) & AGE_WORDS or re.search(r"\d", ev.text)):
                continue  # "children" is not an age group
            if name == "affected_count" and _same_number(raw, "deaths_count", ev, value, text, self):
                continue  # the number that died ("maybe 30 so far" sheep dying) is not the number sick
            rule = fields.get(name)
            if rule is not None and rule.autofill:
                if not _same(name, rule.value, value):
                    fields[name] = replace(rule, confidence=CONFLICT)
                    notes.append(f"model disagrees on {name}: {value!r}")
                continue
            if rule is not None and name in AGREE_FIELDS and CONFLICT < rule.confidence < AUTOFILL_THRESHOLD:
                if _same(name, rule.value, value):
                    fields[name] = replace(rule, confidence=MODEL)
                    notes.append(f"model agrees on {name}")
                continue  # unsure rules value and a different model value: left to be asked
            fields[name] = Found(value, MODEL, [ev], "model")

        # a sub-county decides its region; drop a model region that contradicts it
        sub, reg = fields.get("sub_county"), fields.get("region")
        if sub and sub.autofill and sub.value in sub_region:
            want = sub_region[sub.value]
            if reg is None or (reg.method == "model" and reg.value != want):
                fields["region"] = Found(want, MODEL, list(sub.evidence), "model")

        self._symptoms(fields, raw, text, vocab, danger, notes)

        dead = raw.get("animal_deaths")
        if (
            isinstance(dead, dict)
            and dead.get("value") is True
            and self._evidence(text, dead.get("quote"))
            and "animal deaths" not in danger
        ):
            danger.append("animal deaths")
        deaths = fields.get("deaths_count")
        if deaths and deaths.autofill and deaths.value and "deaths" not in danger:
            danger.append("deaths")
        count = fields.get("affected_count")
        if count and count.autofill and isinstance(count.value, int) and count.value >= 5 and "cluster" not in danger:
            danger.append("cluster")

        # a grounded "animals died" makes it a report even with no sick person (Extraction.is_report)
        return replace(base, fields=fields, notes=notes, danger_signs=danger, extractor=self.name)

    def _symptoms(
        self, fields: dict, raw: dict, text: str, vocab: Vocabulary, danger: list[str], notes: list[str]
    ) -> None:
        ids = {s["id"].casefold(): s["id"] for s in vocab.symptoms}
        rule = fields.get("symptoms")
        have = list(rule.value) if rule else []
        items = list(rule.items) if rule else []
        evidence = list(rule.evidence) if rule else []
        lexicon = getattr(self.rules, "lexicon", {}) or {}
        used = [(e.start, e.end) for e in evidence]  # words already read as a symptom
        added = False
        for s in raw.get("symptoms") or []:
            if not isinstance(s, dict) or not isinstance(s.get("id"), str):
                continue
            sid = ids.get(s["id"].casefold())
            ev = self._evidence(text, s.get("quote"))
            if sid is None or ev is None or sid in have:
                continue
            key = symptom_key(sid)
            own = _phrase_spans(text, ev.start, ev.end, [key, *lexicon.get(key, [])])
            if own:
                a0, b0 = max(own, key=lambda x: x[1] - x[0])  # the symptom's own words in the quote
                if any(a < b0 and a0 < b for a, b in used):
                    continue  # those words already gave another symptom ("bloody diarrhoea" -> not Diarrhea too)
            elif any(a <= ev.start and ev.end <= b for a, b in used):
                continue
            sign = DANGER_SYMPTOMS.get(sid.casefold().split(" (")[0])
            if sign and sign not in danger:
                danger.append(sign)
            if not own:
                notes.append(f"model suggests {sid}: {ev.text!r} (not filled in)")
                continue
            used.append((a0, b0))
            have.append(sid)
            evidence.append(ev)
            items.append({"id": sid, "confidence": MODEL, "method": "model", "evidence": [ev.to_dict()]})
            added = True
        if not added:
            return
        if rule is not None and rule.autofill:
            fields["symptoms"] = replace(rule, value=have, evidence=evidence, items=items)
        else:
            fields["symptoms"] = Found(have, MODEL, evidence, "model", items)



class ReplayExtractor(ModelExtractor):
    """The merge run again on raw model answers saved by an earlier run (ModelExtractor.raw_log), with no server:
    to tune the merge offline. A message with no saved answer, or a saved error, counts as the model unavailable."""

    def __init__(self, rules: Extractor, answers: dict, model: str = "replay"):
        super().__init__(rules, "http://replay", model, client=httpx.Client())
        self.answers = answers

    def _ask(self, text: str, vocab: Vocabulary, today: date) -> dict:
        raw = self.answers.get(text)
        if not isinstance(raw, dict) or "_error" in raw:
            raise LookupError("no saved answer")
        return raw

def _phrase_spans(text: str, start: int, end: int, phrases) -> list[tuple[int, int]]:
    """Where any of the phrases occur between start and end, as whole words; a one-word phrase of 4+ letters may
    take an ending ("itch" in "itching")."""
    low, out = text.lower(), []
    for p in phrases:
        p = " ".join(words(p))
        if not p:
            continue
        tail = r"\w*" if " " not in p and len(p) >= 4 else ""
        pat = r"(?<!\w)" + r"\s+".join(map(re.escape, p.split())) + tail + r"(?!\w)"
        out += [(m.start(), m.end()) for m in re.finditer(pat, low[start:end])]
    return [(a + start, b + start) for a, b in out]


def _area_names(vocab: Vocabulary) -> dict:
    """Each region and sub-county id with the names that say it (label and aliases, as words)."""
    names: dict = {}
    for r in [*vocab.regions, *vocab.sub_counties]:
        names[r["id"]] = {" ".join(words(n)) for n in [r["label"], *(r.get("aliases") or [])] if words(n)}
    for s in vocab.sub_counties:  # a sub-county named also says its region
        names.setdefault(s["region"], set()).update(names[s["id"]])
    names["any"] = {n for k, v in names.items() for n in v}
    return names


def _is_area(value: str, names: dict) -> bool:
    """A place name that is only a region or sub-county name, allowing a misspelling ("Lokichoggio")."""
    v = " ".join(words(value))
    return v in names["any"] or bool(difflib.get_close_matches(v, list(names["any"]), n=1, cutoff=0.85))


def _same_number(raw: dict, other: str, ev: Evidence, value, text: str, ex) -> bool:
    """The model gave the same number for `other` (deaths) from the same words of the message."""
    item = raw.get(other)
    if not isinstance(item, dict) or item.get("value") != value:
        return False
    o = ex._evidence(text, item.get("quote"))
    if o is None:
        return False
    nums = [m.span() for m in re.finditer(r"\d+", text[ev.start : ev.end])]
    return any(ev.start + a < o.end and o.start < ev.start + b for a, b in nums) or (o.start, o.end) == (
        ev.start,
        ev.end,
    )


def _names_area(quote: str, value: str, names: dict) -> bool:
    q = " " + " ".join(words(quote)) + " "
    return any(f" {n} " in q for n in names.get(value, ()))


def _same(name: str, a, b) -> bool:
    if name == "location_name":  # "Ifo 2 camp, block 7" is "Ifo 2 camp block 7"
        x, y = " ".join(words(str(a))), " ".join(words(str(b)))
        return bool(x and y) and (x in y or y in x)
    if isinstance(a, str) and isinstance(b, str):
        return a.casefold() == b.casefold()
    return a == b

