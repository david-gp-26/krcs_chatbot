"""The surveillance app's own services: a directory of its pages, and the places reports can be counted by
(docs/frappe_interface.md §2b).

Frappe sends the catalogue as `app` in the corpus payload; data/app_reference.json is the fallback. Each service
names the capability its page needs, and users are only offered the services their capabilities allow.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from .normalise import contains_phrase, normalise

# A named service is only looked up when the message asks where something is or how to get to it.
NAVIGATION_PHRASES = [
    "where can i",
    "where do i",
    "where is",
    "where are",
    "how do i open",
    "how do i access",
    "how do i get to",
    "how can i access",
    "how can i open",
    "go to",
    "take me to",
    "open the",
    "link to",
    "show me the",
    "iko wapi",
    "ziko wapi",
    "nitapata wapi",
    "naweza kupata wapi",
    "nipeleke",
    "fungua",
]


@dataclass(frozen=True)
class ServiceEntry:
    key: str
    label: str
    path: str
    description: str
    capability: str | None = None
    description_sw: str = ""
    aliases: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, raw: dict) -> ServiceEntry:
        return cls(
            key=raw["key"],
            label=raw["label"],
            path=raw["path"],
            description=raw.get("description") or "",
            capability=raw.get("capability") or None,
            description_sw=raw.get("description_sw") or "",
            aliases=tuple(normalise(a) for a in [raw["label"], *raw.get("aliases", [])]),
        )

    def allowed(self, capabilities: Sequence[str] | None) -> bool:
        """Services without a capability are open to every signed-in user. Without the user's capabilities,
        only those are offered."""
        return self.capability is None or (capabilities is not None and self.capability in capabilities)

    def describe(self, language: str) -> str:
        return (self.description_sw if language == "sw" else "") or self.description


def _place_phrases(names: Sequence[str]) -> dict[str, list[str]]:
    """Name -> phrases to match. "Murang'a" matches both "murang a" and "muranga"."""
    out: dict[str, list[str]] = {}
    for name in names:
        phrases = {normalise(name), normalise(name.replace("'", "").replace("’", ""))}
        out[name] = sorted(p for p in phrases if p)
    return out


@dataclass
class AppData:
    services: list[ServiceEntry] = field(default_factory=list)
    regions: dict[str, list[str]] = field(default_factory=dict)
    sub_counties: dict[str, list[str]] = field(default_factory=dict)
    # Base URL of the app's pages ("https://<site>/surveillance"); service paths are appended to it.
    url: str = ""

    @classmethod
    def from_dict(cls, raw: dict | None) -> AppData:
        raw = raw or {}
        return cls(
            services=[ServiceEntry.from_dict(s) for s in raw.get("services", [])],
            regions=_place_phrases(raw.get("regions", [])),
            sub_counties=_place_phrases(raw.get("sub_counties", [])),
            url=(raw.get("url") or "").rstrip("/"),
        )

    @classmethod
    def load(cls, path: Path) -> AppData:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def with_base(self, app_url: str, site_url: str) -> AppData:
        """Links made absolute: `app_url` replaces the base; otherwise a relative base is put under `site_url`."""
        if app_url:
            return replace(self, url=app_url.rstrip("/"))
        if site_url and not self.url.startswith(("http://", "https://")):
            return replace(self, url=site_url.rstrip("/") + "/" + self.url.lstrip("/"))
        return self

    def link(self, service: ServiceEntry) -> str:
        return f"{self.url}{service.path}"

    def available(self, capabilities: Sequence[str] | None) -> list[ServiceEntry]:
        return [s for s in self.services if s.allowed(capabilities)]

    def find_service(self, text: str) -> ServiceEntry | None:
        """The service a navigation question names ("where can I see the map?"), by its longest alias."""
        norm = normalise(text)
        if not any(contains_phrase(norm, p) for p in NAVIGATION_PHRASES):
            return None
        best: tuple[int, ServiceEntry] | None = None
        for s in self.services:
            for alias in s.aliases:
                if contains_phrase(norm, alias) and (best is None or len(alias) > best[0]):
                    best = (len(alias), s)
        return best[1] if best else None
