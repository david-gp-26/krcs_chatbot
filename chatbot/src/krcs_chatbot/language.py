"""Lightweight English / Kiswahili detection, used only when the caller does not pass a language.

Frappe should normally pass the user's registered language; this is a fallback.

Field messages are often Sheng (Nairobi urban slang) or code-switched English and Kiswahili: "Niko na suspected
cholera cases tatu, nireport aje?". Replies only come in English or Kiswahili, so Sheng and mixed messages are
answered in Kiswahili. That is the nearest language the user has shown they read, and the one their Kiswahili
words (or Swahili-inflected English verbs such as "nireport") show they are writing in. The variety detected
("en", "sw", "sheng" or "mixed") goes to the trace so match rates can be checked per variety.

The Sheng word list is a draft for the Kiswahili reviewer, like data/disease_aliases.json.
"""

from __future__ import annotations

from dataclasses import dataclass

from .normalise import sheng_verb_root, tokenize

_SW_MARKERS = {
    "nini",
    "na",
    "ya",
    "wa",
    "kwa",
    "ni",
    "je",
    "gani",
    "vipi",
    "lini",
    "nifanye",
    "tufanye",
    "nikishuku",
    "mgonjwa",
    "wagonjwa",
    "watu",
    "watoto",
    "mtoto",
    "kuna",
    "tuna",
    "hatua",
    "dalili",
    "kuripoti",
    "ripoti",
    "rufaa",
    "jamii",
    "homa",
    "kuhara",
    "kutapika",
    "upele",
    "kipindupindu",
    "surua",
    "habari",
    "jambo",
    "naweza",
    "kufanya",
    "nani",
    "wapi",
    "sana",
    # Common function words and verb forms seen in code-switched messages.
    "niko",
    "tuko",
    "yuko",
    "wako",
    "kama",
    "ikiwa",
    "kuhusu",
    "tena",
    "haraka",
    "zipi",
    "upi",
    "ipi",
    "nimpeleke",
    "nitajua",
    "ana",
    "wana",
    "ame",
    "wame",
    "kidogo",
    "saa",
    "hii",
    "mtaa",
    "sasa",
    "vile",
    "jamaa",
}
# Sheng words that are not standard Kiswahili or English. Kept to words that are unambiguous in a health
# message: "form", "fiti" and "poa" are left out because they also occur in English text or in plain Kiswahili.
_SHENG_MARKERS = {
    "aje",
    "niaje",
    "msee",
    "wasee",
    "mse",
    "mtoi",
    "watoi",
    "manze",
    "maze",
    "bana",
    "buda",
    "mathe",
    "masa",
    "manzi",
    "msupa",
    "mbogi",
    "keja",
    "ocha",
    "doh",
    "ganji",
    "mullah",
    "venye",
    "noma",
    "wueh",
    "kubonga",
    "bonga",
    "nadai",
    "kudai",
    "cheki",
    "kucheki",
    "nicheki",
    "nikicheki",
    "skia",
    "nimeskia",
    "kuskia",
    "kitambo",
    "sahii",
    "fom",
}
_EN_MARKERS = {
    "what",
    "how",
    "should",
    "do",
    "the",
    "a",
    "is",
    "are",
    "i",
    "we",
    "if",
    "suspect",
    "case",
    "cases",
    "people",
    "report",
    "refer",
    "when",
    "who",
    "where",
    "have",
    "with",
    "of",
    "to",
    "and",
    "symptoms",
    "signs",
    "hello",
    "patient",
    "child",
    "children",
}


@dataclass(frozen=True)
class LanguageGuess:
    language: str  # the reply language: "en" or "sw"
    variety: str  # what the message looks like: "en", "sw", "sheng" or "mixed"
    sw: int = 0
    en: int = 0
    sheng: int = 0


def classify_language(text: str, default: str = "en") -> LanguageGuess:
    tokens = tokenize(text)
    sw = sum(t in _SW_MARKERS for t in tokens)
    en = sum(t in _EN_MARKERS for t in tokens)
    # Sheng words, and English verbs carrying Swahili prefixes ("nireport", "amecollapse", "nimcall").
    sheng = sum(t in _SHENG_MARKERS or sheng_verb_root(t) is not None for t in tokens)

    if sheng:
        return LanguageGuess("sw", "sheng", sw, en, sheng)
    if sw and en:
        # Code-switched: answer in the language that carries the sentence, Kiswahili on a tie, since a writer
        # who mixes in Kiswahili reads it.
        return LanguageGuess("sw" if sw >= en else "en", "mixed", sw, en, sheng)
    if sw:
        return LanguageGuess("sw", "sw", sw, en, sheng)
    if en:
        return LanguageGuess("en", "en", sw, en, sheng)
    return LanguageGuess(default, default, sw, en, sheng)


def detect_language(text: str, default: str = "en") -> str:
    return classify_language(text, default).language
