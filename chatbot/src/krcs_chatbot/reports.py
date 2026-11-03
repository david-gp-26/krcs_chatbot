"""Case Report counts (docs/frappe_interface.md §3a).

A count question ("How many cholera reports in Nairobi this week, by channel?") is turned into a structured
query: fixed filters on known Case Report fields, a date range and an optional grouping. The service never
reads case reports. Frappe runs the query as the asking user, so its own permissions decide what is counted,
and fills the count into the fixed message returned here.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date, timedelta

from .app_services import AppData
from .normalise import AliasData, QueryAnalysis, contains_phrase

DOCTYPE = "Case Report"
DATE_FIELD = "creation"
REQUIRED_CAPABILITY = "view_reports"

# Case Report Select options (KRCS-Surveillance-WebApp case_report.json) -> phrases.
CHANNELS = {
    "WhatsApp": ["whatsapp", "whats app"],
    "SMS": ["sms", "text message", "text messages"],
    "USSD": ["ussd"],
    "Web": ["web", "website"],
    "Mobile": ["mobile", "mobile app", "simu"],
}
STATUSES = {
    "Submitted": ["submitted"],
    "Reviewed": ["reviewed"],
    "Linked": ["linked"],
    "Investigating": ["investigating", "under investigation", "being investigated", "inachunguzwa", "zinachunguzwa"],
    "Closed": ["closed", "imefungwa", "zimefungwa", "zilizofungwa"],
}
SEVERITIES = {
    "Critical": ["critical", "severe"],
    "Moderate": ["moderate"],
    "Low": ["low severity", "mild"],
}
SIGNAL_TYPES = {
    "Suspected Outbreak": ["suspected outbreak", "suspected outbreaks"],
    "Community Signal": ["community signal", "community signals"],
    "Facility Signal": ["facility signal", "facility signals"],
}
GROUP_BY = {
    "sub_county": [
        "by sub county",
        "per sub county",
        "by subcounty",
        "per subcounty",
        "each sub county",
        "kwa kaunti ndogo",
        "kila kaunti ndogo",
    ],
    "region": [
        "by region",
        "per region",
        "each region",
        "by county",
        "per county",
        "each county",
        "kwa mkoa",
        "kwa kila mkoa",
        "kwa kaunti",
        "kwa kila kaunti",
        "kila kaunti",
    ],
    "suspected_disease": [
        "by disease",
        "per disease",
        "each disease",
        "kwa ugonjwa",
        "kwa kila ugonjwa",
        "kwa magonjwa",
    ],
    "channel": ["by channel", "per channel", "each channel", "kwa njia", "kwa kila njia"],
    "status": ["by status", "per status", "kwa hali"],
    "severity": ["by severity", "per severity", "kwa ukali"],
    "signal_type": ["by signal type", "by type", "per type", "kwa aina"],
}
MY_PLACE = ["my region", "my county", "my area", "mkoa wangu", "kaunti yangu", "eneo langu"]
# A summary without a grouping is broken down by disease.
SUMMARY_PHRASES = ["summary", "summarize", "summarise", "breakdown", "overview", "muhtasari"]
RECENT_PHRASES = ["recent", "recently", "karibuni", "hivi karibuni"]

_MONTHS = {
    m: i
    for i, names in enumerate(
        [
            (),
            ("january", "januari"),
            ("february", "februari"),
            ("march", "machi"),
            ("april", "aprili"),
            ("mei",),
            ("june", "juni"),
            ("july", "julai"),
            ("august", "agosti"),
            ("september", "septemba"),
            ("october", "oktoba"),
            ("november", "novemba"),
            ("december", "desemba"),
        ]
    )
    for m in names
}
_NUMBERS = {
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
}
_LAST_N = re.compile(r"\b(?:last|past|previous) (\d+|" + "|".join(_NUMBERS) + r") (day|week|month)s?\b")
_LAST_N_SW = re.compile(r"\b(siku|wiki|miezi) (\d+) (?:zilizopita|iliyopita)\b")
_YEAR = re.compile(r"\b(20\d\d)\b")


@dataclass(frozen=True)
class Period:
    start: date
    end: date
    # Template key in PERIOD_NAMES, and its values.
    name: str
    n: int = 0
    month: int = 0
    year: int = 0


@dataclass
class ReportQuery:
    filters: dict[str, list[str]] = field(default_factory=dict)  # Case Report field -> accepted values
    period: Period | None = None  # None = all time
    group_by: str | None = None

    def frappe_filters(self) -> list[list]:
        """Filters in Frappe's [field, operator, value] form, ready for frappe.get_list."""
        out: list[list] = [[f, "=", v[0]] if len(v) == 1 else [f, "in", v] for f, v in self.filters.items()]
        if self.period:
            out.append([DATE_FIELD, "between", [self.period.start.isoformat(), self.period.end.isoformat()]])
        return out

    def to_dict(self) -> dict:
        return {
            "doctype": DOCTYPE,
            "filters": self.frappe_filters(),
            "group_by": self.group_by,
            "date_field": DATE_FIELD,
            "from_date": self.period.start.isoformat() if self.period else None,
            "to_date": self.period.end.isoformat() if self.period else None,
        }


def _match_table(norm: str, table: dict[str, list[str]]) -> list[str]:
    return [value for value, phrases in table.items() if any(contains_phrase(norm, p) for p in phrases)]


def _month_back(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 - months, 12)
    year, month = d.year + y, m + 1
    return date(year, month, min(d.day, calendar.monthrange(year, month)[1]))


def _month_range(year: int, month: int, today: date) -> tuple[date, date]:
    end = date(year, month, calendar.monthrange(year, month)[1])
    return date(year, month, 1), min(end, today)


def parse_period(norm: str, today: date) -> Period | None:
    """The date range a question names, or None for all time. Weeks start on Monday, as in Weekly Count."""
    m = _LAST_N.search(norm) or _LAST_N_SW.search(norm)
    if m:
        unit, raw = (m.group(2), m.group(1)) if m.re is _LAST_N else (m.group(1), m.group(2))
        n = int(raw) if raw.isdigit() else _NUMBERS[raw]
        if n >= 1:
            unit = {"siku": "day", "wiki": "week", "miezi": "month"}.get(unit, unit)
            if unit == "month":
                start = _month_back(today, n) + timedelta(days=1)
            else:
                start = today - timedelta(days=n * (7 if unit == "week" else 1) - 1)
            return Period(start, today, f"last_{unit}s", n=n)

    monday = today - timedelta(days=today.weekday())
    first = today.replace(day=1)
    named = [
        (["today", "leo"], lambda: Period(today, today, "today")),
        (["yesterday", "jana"], lambda: Period(today - timedelta(days=1), today - timedelta(days=1), "yesterday")),
        (["this week", "wiki hii"], lambda: Period(monday, today, "this_week")),
        (
            ["last week", "previous week", "wiki iliyopita"],
            lambda: Period(monday - timedelta(days=7), monday - timedelta(days=1), "last_week"),
        ),
        (["past week"], lambda: Period(today - timedelta(days=6), today, "last_days", n=7)),
        (["this month", "mwezi huu"], lambda: Period(first, today, "this_month")),
        (
            ["last month", "previous month", "mwezi uliopita"],
            lambda: Period(*_month_range(_month_back(first, 1).year, _month_back(first, 1).month, today), "last_month"),
        ),
        (["past month"], lambda: Period(_month_back(today, 1) + timedelta(days=1), today, "last_months", n=1)),
        (["this year", "mwaka huu"], lambda: Period(date(today.year, 1, 1), today, "this_year")),
        (
            ["last year", "previous year", "mwaka uliopita", "mwaka jana"],
            lambda: Period(date(today.year - 1, 1, 1), date(today.year - 1, 12, 31), "last_year"),
        ),
    ]
    # Longest phrase first, so "mwaka jana" (last year) is not read as "jana" (yesterday).
    for phrases, make in sorted(named, key=lambda t: -max(len(p) for p in t[0])):
        if any(contains_phrase(norm, p) for p in phrases):
            return make()

    year_match = _YEAR.search(norm)
    year = int(year_match.group(1)) if year_match else None
    tokens = norm.split()
    month = None
    for i, t in enumerate(tokens):
        if t in _MONTHS:
            month = _MONTHS[t]
        elif t == "may" and (
            (i and tokens[i - 1] in ("in", "during", "since")) or (i + 1 < len(tokens) and _YEAR.match(tokens[i + 1]))
        ):
            month = 5  # "may" only as a month in "in May" or "May 2026"
    if month:
        y = year or (today.year if month <= today.month else today.year - 1)
        if date(y, month, 1) <= today:
            start, end = _month_range(y, month, today)
            return Period(start, end, "month", month=month, year=y)
    if year and year <= today.year:
        return Period(date(year, 1, 1), min(date(year, 12, 31), today), "year", year=year)
    if any(contains_phrase(norm, p) for p in RECENT_PHRASES):
        return Period(today - timedelta(days=6), today, "last_days", n=7)
    return None


def _longest_group(norm: str) -> str | None:
    best: tuple[int, str] | None = None
    for dim, phrases in GROUP_BY.items():
        for p in phrases:
            if contains_phrase(norm, p) and (best is None or len(p) > best[0]):
                best = (len(p), dim)
    return best[1] if best else None


def parse_report_query(analysis: QueryAnalysis, app: AppData, today: date, location: str | None = None) -> ReportQuery:
    norm = analysis.normalised
    q = ReportQuery(period=parse_period(norm, today), group_by=_longest_group(norm))
    if q.group_by is None and any(contains_phrase(norm, p) for p in SUMMARY_PHRASES):
        q.group_by = "suspected_disease"

    if analysis.diseases:
        q.filters["suspected_disease"] = sorted(analysis.diseases)
    regions = [r for r, phrases in app.regions.items() if any(contains_phrase(norm, p) for p in phrases)]
    if not regions and location and any(contains_phrase(norm, p) for p in MY_PLACE):
        regions = [location]
    if regions:
        q.filters["region"] = sorted(regions)
    sub_counties = [s for s, phrases in app.sub_counties.items() if any(contains_phrase(norm, p) for p in phrases)]
    if sub_counties:
        q.filters["sub_county"] = sorted(sub_counties)
    for fieldname, table in (
        ("channel", CHANNELS),
        ("status", STATUSES),
        ("severity", SEVERITIES),
        ("signal_type", SIGNAL_TYPES),
    ):
        values = _match_table(norm, table)
        if values:
            q.filters[fieldname] = values
    return q


PERIOD_NAMES = {
    "en": {
        "today": "today",
        "yesterday": "yesterday",
        "this_week": "this week",
        "last_week": "last week",
        "this_month": "this month",
        "last_month": "last month",
        "this_year": "this year",
        "last_year": "last year",
        "last_days": "last {n} days",
        "last_weeks": "last {n} weeks",
        "last_months": "last {n} months",
        "month": "{month_name} {year}",
        "year": "{year}",
    },
    "sw": {
        "today": "leo",
        "yesterday": "jana",
        "this_week": "wiki hii",
        "last_week": "wiki iliyopita",
        "this_month": "mwezi huu",
        "last_month": "mwezi uliopita",
        "this_year": "mwaka huu",
        "last_year": "mwaka uliopita",
        "last_days": "siku {n} zilizopita",
        "last_weeks": "wiki {n} zilizopita",
        "last_months": "miezi {n} iliyopita",
        "month": "{month_name} {year}",
        "year": "mwaka {year}",
    },
}
MONTH_NAMES = {
    "en": [calendar.month_name[i] for i in range(13)],
    "sw": [
        "",
        "Januari",
        "Februari",
        "Machi",
        "Aprili",
        "Mei",
        "Juni",
        "Julai",
        "Agosti",
        "Septemba",
        "Oktoba",
        "Novemba",
        "Desemba",
    ],
}
GROUP_LABELS = {
    "en": {
        "region": "region",
        "sub_county": "sub-county",
        "suspected_disease": "disease",
        "channel": "channel",
        "status": "status",
        "severity": "severity",
        "signal_type": "signal type",
    },
    "sw": {
        "region": "kaunti",
        "sub_county": "kaunti ndogo",
        "suspected_disease": "ugonjwa",
        "channel": "njia",
        "status": "hali",
        "severity": "ukali",
        "signal_type": "aina ya ishara",
    },
}
TEMPLATES = {
    "en": {
        "subject": "Case reports",
        "suspected_disease": " for {values}",
        "region": " in {values}",
        "sub_county": " in {values} sub-county",
        "channel": " received via {values}",
        "status": " with status {values}",
        "severity": " with severity {values}",
        "signal_type": " of type {values}",
        "or": " or ",
        "period": ", {name} ({start} to {end})",
        "all_time": ", all time",
        "total": ": {count}",
        "grouped": ", by {group}:\n{rows}\nTotal: {count}",
        "footer": "\n(Counted from the case reports you have access to.)",
        "denied": (
            "You do not have permission to view case reports, so I cannot count them. "
            "Ask your administrator if you need access."
        ),
        "unknown_disease": "I can count reports only for these diseases: {diseases}.",
    },
    "sw": {
        "subject": "Ripoti za visa",
        "suspected_disease": " za {values}",
        "region": " katika {values}",
        "sub_county": " katika kaunti ndogo ya {values}",
        "channel": " zilizopokelewa kupitia {values}",
        "status": " zenye hali {values}",
        "severity": " zenye ukali {values}",
        "signal_type": " za aina {values}",
        "or": " au ",
        "period": ", {name} ({start} hadi {end})",
        "all_time": ", tangu mwanzo",
        "total": ": {count}",
        "grouped": ", kwa {group}:\n{rows}\nJumla: {count}",
        "footer": "\n(Zimehesabiwa kutoka kwenye ripoti unazoruhusiwa kuona.)",
        "denied": (
            "Huna ruhusa ya kuona ripoti za visa, kwa hivyo siwezi kuzihesabu. "
            "Muulize msimamizi wako ikiwa unahitaji ruhusa hiyo."
        ),
        "unknown_disease": "Ninaweza kuhesabu ripoti za magonjwa haya pekee: {diseases}.",
    },
}


def _t(language: str) -> dict[str, str]:
    return TEMPLATES.get(language, TEMPLATES["en"])


def period_name(period: Period, language: str) -> str:
    names = PERIOD_NAMES.get(language, PERIOD_NAMES["en"])
    months = MONTH_NAMES.get(language, MONTH_NAMES["en"])
    return names[period.name].format(n=period.n, month_name=months[period.month], year=period.year)


def render_report_count(q: ReportQuery, language: str, aliases: AliasData) -> str:
    """The reply with {count} (and {rows} when grouped) left for Frappe to fill in."""
    t = _t(language)
    parts = [t["subject"]]
    for fieldname, values in q.filters.items():
        shown = [aliases.labels.get(v, v) for v in values] if fieldname == "suspected_disease" else values
        parts.append(t[fieldname].format(values=t["or"].join(shown)))
    if q.period:
        start, end = q.period.start.isoformat(), q.period.end.isoformat()
        parts.append(t["period"].format(name=period_name(q.period, language), start=start, end=end))
    else:
        parts.append(t["all_time"])
    if q.group_by:
        group = GROUP_LABELS.get(language, GROUP_LABELS["en"])[q.group_by]
        parts.append(t["grouped"].replace("{group}", group))
    else:
        parts.append(t["total"])
    return "".join(parts) + t["footer"]


def render_report_denied(language: str) -> str:
    return _t(language)["denied"]


def render_unknown_disease(language: str, diseases: list[str]) -> str:
    return _t(language)["unknown_disease"].format(diseases=", ".join(diseases))
