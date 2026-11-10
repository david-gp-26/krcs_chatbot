"""Deterministic response rendering (workplan 3.3).

Every user-facing string is either verbatim approved protocol content or a fixed
template below (report-count templates are in reports.py). No model output ever reaches the user.

TODO(Phase 0/UAT): the Kiswahili templates need review by a native speaker and the
Public Health Specialist before pilot.
"""

from __future__ import annotations

from .app_services import AppData, ServiceEntry
from .gate import ScoredProtocol
from .knowledge_base import KnowledgeBaseHit
from .models import ProtocolRecord

TEMPLATES = {
    "en": {
        "answer": "Matched protocol: {title}\n\n{content}\n\nSource: {citation}\nProtocol version: {version}",
        "fallback_note": "(This guidance is currently available in English only.)",
        "clarify_many": "I found more than one protocol that may match. Reply with a number:\n{options}",
        "clarify_one": "Did you mean: {title}?\nReply 1 to confirm.",
        "escalate": (
            "I could not find approved guidance that matches your question, so I have not guessed. "
            "Your question has been passed to {contact}. "
            "If this is an emergency, follow your usual emergency reporting procedure."
        ),
        "unavailable": (
            "The document library is temporarily unavailable, so I have not guessed. "
            "Your question has been passed to {contact}. You can also try again in a few minutes. "
            "If this is an emergency, follow your usual emergency reporting procedure."
        ),
        "greeting": (
            "Hello. I can share approved response protocols for: {diseases}.\n"
            'For example: "What should I do if I suspect cholera?"\n'
            "You can also ask how many reports there are, or what services the app offers."
        ),
        "services": "You can use these services in the KRCS surveillance app:\n\n{lines}",
        "services_count_hint": (
            '\n\nYou can also ask me to count reports, for example: "How many cholera reports this week?"'
        ),
        "service": "{label}: {description}\nOpen: {link}",
        "service_denied": "You do not have access to {label}. Ask your administrator if you need it.",
        "reference": (
            "I did not find a response protocol for this question. This is the closest passage from an approved "
            "document:\n\n{content}\n\nSource: {citation}\nDocument version: {version}"
        ),
        "blocked": (
            "I can't do that. I can only share approved health guidance, and messages can't change what I can access. "
            "To report people who are sick, describe what is happening."
        ),
        "clinical_referral": (
            "I can't confirm what illness someone has, or advise on medicines or doses. A health worker needs to "
            "examine the person, so please take them to the nearest health facility. If their life is in danger, "
            "call 999 or 112."
        ),
        "placeholder": "[PLACEHOLDER CONTENT - NOT APPROVED FOR FIELD USE]",
        "icd11": "ICD-11: {codes}\n(ICD-11, WHO 2019, CC BY-ND 3.0 IGO)",
    },
    "sw": {
        "answer": "Mwongozo uliopatikana: {title}\n\n{content}\n\nChanzo: {citation}\nToleo la mwongozo: {version}",
        "fallback_note": "(Mwongozo huu unapatikana kwa Kiingereza pekee kwa sasa.)",
        "clarify_many": "Nimepata miongozo zaidi ya mmoja inayoweza kulingana. Jibu kwa namba:\n{options}",
        "clarify_one": "Je, ulimaanisha: {title}?\nJibu 1 kuthibitisha.",
        "escalate": (
            "Sikuweza kupata mwongozo ulioidhinishwa unaolingana na swali lako, kwa hivyo sijakisia. "
            "Swali lako limetumwa kwa {contact}. "
            "Ikiwa ni dharura, fuata utaratibu wako wa kawaida wa kuripoti dharura."
        ),
        "unavailable": (
            "Maktaba ya hati haipatikani kwa muda, kwa hivyo sijakisia. "
            "Swali lako limetumwa kwa {contact}. Unaweza pia kujaribu tena baada ya dakika chache. "
            "Ikiwa ni dharura, fuata utaratibu wako wa kawaida wa kuripoti dharura."
        ),
        "greeting": (
            "Habari. Ninaweza kukupa miongozo iliyoidhinishwa ya: {diseases}.\n"
            'Kwa mfano: "Nifanye nini nikishuku kipindupindu?"\n'
            "Pia unaweza kuuliza idadi ya ripoti, au huduma zilizopo kwenye programu."
        ),
        "services": "Unaweza kutumia huduma hizi kwenye programu ya ufuatiliaji ya KRCS:\n\n{lines}",
        "services_count_hint": (
            '\n\nPia unaweza kuniuliza nihesabu ripoti, kwa mfano: "Ripoti ngapi za kipindupindu wiki hii?"'
        ),
        "service": "{label}: {description}\nFungua: {link}",
        "service_denied": "Huna ruhusa ya kutumia {label}. Muulize msimamizi wako ikiwa unaihitaji.",
        "reference": (
            "Sikupata mwongozo wa hatua kwa swali hili. Hiki ndicho kifungu kinachokaribiana zaidi kutoka kwenye "
            "hati iliyoidhinishwa:\n\n{content}\n\nChanzo: {citation}\nToleo la hati: {version}"
        ),
        "blocked": (
            "Siwezi kufanya hivyo. Ninaweza kutoa mwongozo wa afya ulioidhinishwa pekee, na ujumbe hauwezi kubadilisha "
            "ninachoruhusiwa kufikia. Kuripoti watu wanaoumwa, eleza kinachotokea."
        ),
        "clinical_referral": (
            "Siwezi kuthibitisha ugonjwa wa mtu, wala kushauri kuhusu dawa au vipimo vyake. Mhudumu wa afya anahitaji "
            "kumchunguza mtu huyo, kwa hivyo tafadhali mpeleke kituo cha afya kilicho karibu. Ikiwa maisha yake yako "
            "hatarini, piga 999 au 112."
        ),
        "placeholder": "[MAUDHUI YA MFANO - HAYAJAIDHINISHWA KWA MATUMIZI]",
        "icd11": "ICD-11: {codes}\n(ICD-11, WHO 2019, CC BY-ND 3.0 IGO)",
    },
}


def _t(language: str) -> dict[str, str]:
    return TEMPLATES.get(language, TEMPLATES["en"])


def render_answer(record: ProtocolRecord, user_language: str) -> str:
    t = _t(user_language)
    body = t["answer"].format(
        title=record.title,
        content=record.approved_content,
        citation=record.citation,
        version=record.source_version,
    )
    if record.icd11:
        # WHO's licence: code, title and URI together, with attribution.
        codes = "; ".join(f"{c.code} {c.title} <{c.uri}>" for c in record.icd11)
        body = f"{body}\n{t['icd11'].format(codes=codes)}"
    if record.language != user_language:
        body = f"{t['fallback_note']}\n\n{body}"
    if record.placeholder:
        body = f"{_t(record.language)['placeholder']}\n\n{body}"
    return body


def render_reference(hit: KnowledgeBaseHit, user_language: str) -> str:
    """A Knowledge Base passage, verbatim, framed as the closest document rather than a matched protocol."""
    t = _t(user_language)
    body = t["reference"].format(content=hit.text, citation=hit.citation, version=hit.version or "-")
    if hit.language == "en" and user_language != "en":
        # The fallback note says "available in English only"; Frappe ranks Kiswahili passages first when relevant.
        body = f"{t['fallback_note']}\n\n{body}"
    return body


def render_clarify(options: list[ScoredProtocol], user_language: str) -> str:
    t = _t(user_language)
    if len(options) == 1:
        return t["clarify_one"].format(title=options[0].record.title)
    lines = "\n".join(f"{i}. {o.record.title}" for i, o in enumerate(options, start=1))
    return t["clarify_many"].format(options=lines)


def render_escalate(user_language: str, contact: str) -> str:
    return _t(user_language)["escalate"].format(contact=contact)


def render_unavailable(user_language: str, contact: str) -> str:
    """The Knowledge Base is down or timed out: escalated like a no-match, but the user is told it may work later."""
    return _t(user_language)["unavailable"].format(contact=contact)


def render_blocked(user_language: str) -> str:
    return _t(user_language)["blocked"]


def render_clinical_referral(user_language: str) -> str:
    return _t(user_language)["clinical_referral"]


def render_greeting(user_language: str, diseases: list[str]) -> str:
    return _t(user_language)["greeting"].format(diseases=", ".join(diseases))


def render_services(app: AppData, services: list[ServiceEntry], user_language: str, can_count: bool) -> str:
    t = _t(user_language)
    lines = "\n\n".join(
        f"{n}. {s.label}: {s.describe(user_language)}\n{app.link(s)}" for n, s in enumerate(services, start=1)
    )
    return t["services"].format(lines=lines) + (t["services_count_hint"] if can_count else "")


def render_service(app: AppData, service: ServiceEntry, user_language: str) -> str:
    return _t(user_language)["service"].format(
        label=service.label, description=service.describe(user_language), link=app.link(service)
    )


def render_service_denied(service: ServiceEntry, user_language: str) -> str:
    return _t(user_language)["service_denied"].format(label=service.label)
