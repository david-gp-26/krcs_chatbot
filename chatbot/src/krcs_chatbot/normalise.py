"""Query normalisation and deterministic alias / synonym matching (workplan 3.1, 7.3)."""

from __future__ import annotations

import difflib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from .models import ActionStage

_NON_ALNUM = re.compile(r"[^a-z0-9]+")

# Single-token aliases at least this long are also matched approximately, to absorb
# common misspellings ("kolera", "kipindupind"). Shorter ones (e.g. "awd") must match exactly.
FUZZY_MIN_LEN = 5
FUZZY_CUTOFF = 0.84
# Within multi-word phrases, words of at least this length may be misspelt ("wat" for "what").
FUZZY_MIN_WORD = 4
# Everyday words one letter away from a keyword of a different meaning; they only ever match exactly.
# "tena" (again) is not "tenga" (isolate), "hata" (even) is not "hatua" (steps).
NO_FUZZY = frozenset({"tena", "hata"})


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).lower()
    return _NON_ALNUM.sub(" ", text).strip()


def tokenize(text: str) -> list[str]:
    return normalise(text).split()


# Sheng and code-switched Kiswahili put Swahili verb prefixes on English verbs: "nireport" (let me report),
# "nimrefer" (should I refer him), "amecollapse" (has collapsed), "nimcheki" (let me check on him). Each such
# token is matched as its English root so the English stage keywords apply. Only the roots listed here are
# recognised, and the token must have a prefix, so plain English and Kiswahili words are never changed.
# Draft list for the Kiswahili reviewer.
_SHENG_VERB_ROOTS = {
    "report": "report",
    "refer": "refer",
    "call": "call",
    "check": "check",
    "cheki": "check",
    "test": "test",
    "isolate": "isolate",
    "notify": "notify",
    "inform": "inform",
    "alert": "alert",
    "sample": "sample",
    "treat": "treat",
    "admit": "admit",
    "vomit": "vomit",
    "collapse": "collapse",
    "protect": "protect",
    "prevent": "prevent",
    "visit": "visit",
    "monitor": "monitor",
    "confirm": "confirm",
    "suspect": "suspect",
    "handle": "handle",
    "manage": "manage",
    "respond": "respond",
    "tell": "tell",
    "follow": "follow",
}
_SHENG_VERB = re.compile(
    r"^(?:ni|u|a|tu|m|mu|wa|i|ku|ki|li)"  # subject / infinitive
    r"(?:na|li|ta|me|nge|ki|ka|si)?"  # tense / condition
    r"(?:mw|m|wa|ku|ni|tu)?"  # object
    rf"({'|'.join(sorted(_SHENG_VERB_ROOTS, key=len, reverse=True))})"
    r"(?:iwe|ishwa|ishe|iwa|we|wa|e|i|a)?$"  # Swahili verb endings
)


def sheng_verb_root(token: str) -> str | None:
    """The English root of a Swahili-prefixed English verb ("nireport" -> "report"), else None."""
    if token in _SHENG_VERB_ROOTS:  # a bare root: only a Sheng spelling ("cheki") changes
        return _SHENG_VERB_ROOTS[token] if _SHENG_VERB_ROOTS[token] != token else None
    m = _SHENG_VERB.match(token)
    return _SHENG_VERB_ROOTS[m.group(1)] if m else None


def unsheng(norm: str) -> str:
    """Normalised text with Swahili-prefixed English verbs replaced by their roots."""
    return " ".join(sheng_verb_root(t) or t for t in norm.split())


def contains_phrase(norm_query: str, phrase: str) -> bool:
    return f" {phrase} " in f" {norm_query} "


def _fuzzy_phrase(tokens: list[str], phrase: str) -> bool:
    """Multi-word phrase with misspelt words ("wat to do" for "what to do"): consecutive query tokens where
    every phrase word of FUZZY_MIN_WORD+ letters is a close match and shorter words match exactly. At least
    one word must match exactly, so a phrase is never matched on spelling similarity alone."""
    words = phrase.split()
    n = len(words)
    for i in range(len(tokens) - n + 1):
        window = tokens[i : i + n]
        if not any(w == t for w, t in zip(words, window, strict=True)):
            continue
        if all(
            w == t
            or (
                len(w) >= FUZZY_MIN_WORD
                and t not in NO_FUZZY
                and difflib.SequenceMatcher(None, w, t).ratio() >= FUZZY_CUTOFF
            )
            for w, t in zip(words, window, strict=True)
        ):
            return True
    return False


@dataclass
class QueryAnalysis:
    normalised: str
    diseases: list[str] = field(default_factory=list)
    unsupported_diseases: list[str] = field(default_factory=list)
    stages: list[ActionStage] = field(default_factory=list)
    # Set by the pipeline: False when only the reranker could make the match confident (see gate.decide).
    answer_allowed: bool = True

    def expansion_terms(self, aliases: AliasData) -> list[str]:
        """Canonical terms appended to the query so Kiswahili or misspelt input still hits English index text."""
        terms: list[str] = []
        for d in self.diseases:
            terms.append(d)
            terms.extend(aliases.disease_aliases.get(d, []))
        for s in self.stages:
            terms.append(s.value.replace("_", " "))
        return terms


@dataclass
class AliasData:
    disease_aliases: dict[str, list[str]]
    unsupported_aliases: dict[str, list[str]]
    stage_keywords: dict[ActionStage, list[str]]
    # Display names keyed by disease key (e.g. "afp-polio" -> "Polio (AFP)"); the key is used when absent.
    labels: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> AliasData:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, raw: dict) -> AliasData:
        return cls(
            disease_aliases={d: [normalise(a) for a in v["aliases"]] for d, v in raw["diseases"].items()},
            unsupported_aliases={d: [normalise(a) for a in v] for d, v in raw.get("unsupported_diseases", {}).items()},
            stage_keywords={ActionStage(s): [normalise(k) for k in v] for s, v in raw["stage_keywords"].items()},
            labels={d: v["label"] for d, v in raw["diseases"].items() if v.get("label")},
        )

    def disease_labels(self) -> list[str]:
        """Supported diseases as shown to users, alphabetically."""
        return sorted((self.labels.get(d, d) for d in self.disease_aliases), key=str.lower)

    def _match(self, norm_query: str, table: dict) -> list:
        """Names whose phrases occur in the query. A name matched only by a phrase nested inside a
        longer phrase of another name is dropped ("hatua" inside "hatua za jamii")."""
        tokens = norm_query.split()
        fuzzy_tokens = [t for t in tokens if t not in NO_FUZZY]
        matched: dict = {}  # name -> longest matching phrase
        for name, phrases in table.items():
            for phrase in phrases:
                if " " in phrase:
                    hit = contains_phrase(norm_query, phrase) or _fuzzy_phrase(tokens, phrase)
                else:
                    hit = contains_phrase(norm_query, phrase) or (
                        len(phrase) >= FUZZY_MIN_LEN
                        and bool(difflib.get_close_matches(phrase, fuzzy_tokens, n=1, cutoff=FUZZY_CUTOFF))
                    )
                if hit and len(phrase) > len(matched.get(name, "")):
                    matched[name] = phrase
        return [
            name
            for name, phrase in matched.items()
            if not any(other != name and contains_phrase(p, phrase) and p != phrase for other, p in matched.items())
        ]

    def analyse(self, query: str) -> QueryAnalysis:
        norm = unsheng(normalise(query))
        return QueryAnalysis(
            normalised=norm,
            diseases=self._match(norm, self.disease_aliases),
            unsupported_diseases=self._match(norm, self.unsupported_aliases),
            stages=self._match(norm, self.stage_keywords),
        )
