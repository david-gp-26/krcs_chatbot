"""Report counts (docs/frappe_interface.md §3a) and the app's service directory (§2b)."""

from datetime import date

import pytest

from frappe_side.reports import QueryRejected, fill_count_message, run_query, validate_query
from krcs_chatbot.app_services import AppData
from krcs_chatbot.config import Settings
from krcs_chatbot.intent import Intent, classify_intent
from krcs_chatbot.pipeline import ChatRequest, ResponseSupportPipeline
from krcs_chatbot.reports import parse_period

from .conftest import TODAY

SO = ["Surveillance Officer"]
ALL_CAPS = ["view_reports", "view_alerts", "view_surveillance_map", "view_analytics", "view_users", "view_audit_log"]


def ask(pipeline, message, capabilities=ALL_CAPS, location="Nairobi", **kw):
    return pipeline.chat(ChatRequest(message, SO, location=location, capabilities=capabilities, **kw))


@pytest.mark.parametrize(
    "text",
    [
        "How many cholera reports this week?",
        "how many cases were reported in Nairobi",
        "number of case reports last month",
        "Show cholera cases by region",
        "Summarize recent case reports",
        "count reports by channel",
        "ripoti ngapi za kipindupindu wiki hii?",
        "idadi ya kesi za surua mwaka huu",
    ],
)
def test_count_questions_are_routed_to_report_count(text):
    assert classify_intent(text).intent == Intent.REPORT_COUNT


@pytest.mark.parametrize(
    "text, expected",
    [
        ("How many cases make a cholera outbreak?", Intent.MIXED),  # guidance, not a count
        ("How many reports should I send?", Intent.PROTOCOL_QUERY),
        ("We have five people vomiting in Block B.", Intent.SIGNAL_REPORT),
        ("3 cases of diarrhoea at the school, what should we do?", Intent.MIXED),
        ("Who do I report suspected anthrax to?", Intent.PROTOCOL_QUERY),
        ("huduma ya kwanza kwa kipindupindu", Intent.PROTOCOL_QUERY),  # first aid, not "services"
    ],
)
def test_guidance_and_case_reports_are_not_counts(text, expected):
    assert classify_intent(text).intent == expected


def test_protocol_answers_unchanged(pipeline):
    r = ask(pipeline, "Who do I report suspected anthrax to?")
    assert r.outcome == "answer" and r.report_query is None
    # A navigation phrase that names a disease is still a protocol question.
    assert ask(pipeline, "where can I find measles case definition").route == Intent.PROTOCOL_QUERY


def test_count_query_filters_period_and_message(pipeline):
    r = ask(pipeline, "How many cholera reports via WhatsApp in Kisumu this month?")
    assert r.outcome == "count" and r.reason == "report_count" and r.route == Intent.REPORT_COUNT
    q = r.report_query.to_dict()
    assert q["doctype"] == "Case Report" and q["group_by"] is None
    assert q["filters"] == [
        ["suspected_disease", "=", "awd-cholera"],
        ["region", "=", "Kisumu"],
        ["channel", "=", "WhatsApp"],
        ["creation", "between", ["2026-10-01", "2026-10-06"]],
    ]
    assert r.message == (
        "Case reports for Cholera / acute watery diarrhoea (AWD) in Kisumu received via WhatsApp, "
        "this month (2026-10-01 to 2026-10-06): {count}\n(Counted from the case reports you have access to.)"
    )


def test_grouped_count_and_my_region(pipeline):
    r = ask(pipeline, "how many cases were reported in my county in the last 30 days by disease")
    q = r.report_query.to_dict()
    assert q["group_by"] == "suspected_disease"
    assert ["region", "=", "Nairobi"] in q["filters"]
    assert (q["from_date"], q["to_date"]) == ("2026-09-07", "2026-10-06")
    assert "by disease:\n{rows}\nTotal: {count}" in r.message


def test_several_regions_and_all_time(pipeline):
    q = ask(pipeline, "how many reports in Kisumu and Murang'a").report_query.to_dict()
    assert q["filters"] == [["region", "in", ["Kisumu", "Murang'a"]]] and q["from_date"] is None
    assert ask(pipeline, "how many reports in muranga").report_query.filters == {"region": ["Murang'a"]}


def test_kiswahili_count(pipeline):
    r = ask(pipeline, "ripoti ngapi za kipindupindu wiki hii?")
    assert r.language == "sw" and r.message.startswith("Ripoti za visa za Cholera")
    assert "wiki hii (2026-10-05 hadi 2026-10-06): {count}" in r.message


def test_count_needs_view_reports(pipeline):
    r = ask(pipeline, "How many cholera reports this week?", capabilities=["create_reports"])
    assert r.outcome == "info" and r.reason == "missing_capability" and r.report_query is None
    assert "do not have permission to view case reports" in r.message
    # Without capabilities the query is returned and Frappe's own permission check decides.
    assert ask(pipeline, "How many cholera reports this week?", capabilities=None).outcome == "count"


def test_count_for_unsupported_disease(pipeline):
    r = ask(pipeline, "how many mpox reports this year")
    assert r.outcome == "info" and r.reason == "count_disease_unknown" and "Measles" in r.message


@pytest.mark.parametrize(
    "text, start, end",
    [
        ("today", "2026-10-06", "2026-10-06"),
        ("yesterday", "2026-10-05", "2026-10-05"),
        ("this week", "2026-10-05", "2026-10-06"),  # weeks start on Monday
        ("last week", "2026-09-28", "2026-10-04"),
        ("last 7 days", "2026-09-30", "2026-10-06"),
        ("past two weeks", "2026-09-23", "2026-10-06"),
        ("last month", "2026-09-01", "2026-09-30"),
        ("last 3 months", "2026-07-07", "2026-10-06"),
        ("this year", "2026-01-01", "2026-10-06"),
        ("mwaka jana", "2025-01-01", "2025-12-31"),
        ("in september", "2026-09-01", "2026-09-30"),
        ("in december", "2025-12-01", "2025-12-31"),  # the most recent December
        ("may 2025", "2025-05-01", "2025-05-31"),
        ("in 2025", "2025-01-01", "2025-12-31"),
        ("siku 14 zilizopita", "2026-09-23", "2026-10-06"),
    ],
)
def test_periods(text, start, end):
    p = parse_period(text, TODAY)
    assert (p.start.isoformat(), p.end.isoformat()) == (start, end)


def test_no_period_and_may_as_verb():
    assert parse_period("how many reports", TODAY) is None
    assert parse_period("how many reports may be missing", TODAY) is None


def test_service_directory_follows_capabilities(pipeline):
    full = ask(pipeline, "What services are there?")
    assert full.outcome == "info" and full.reason == "service_catalogue" and full.route == Intent.APP_SERVICES
    keys = [s.key for s in full.services]
    assert "reports" in keys and "audit-log" in keys
    assert full.message.startswith("You can use these services in the KRCS surveillance app:\n\n1. Dashboard:")
    assert "\n\n2. Reports: View case reports\n/surveillance/reports\n\n" in full.message
    assert "count reports" in full.message

    chp = ask(pipeline, "what can you do", capabilities=["create_reports"])
    keys = [s.key for s in chp.services]
    assert "record-health-signal" in keys and "reports" not in keys and "audit-log" not in keys
    assert "count reports" not in chp.message


def test_navigation_to_one_service(pipeline):
    r = ask(pipeline, "Where can I see the map?")
    assert r.reason == "service_info" and [s.key for s in r.services] == ["surveillance-map"]
    assert r.message == "Surveillance Map: View the surveillance map\nOpen: /surveillance/surveillance-map"

    denied = ask(pipeline, "Where can I see the map?", capabilities=["view_reports"])
    assert denied.reason == "missing_capability" and denied.services == []

    sw = ask(pipeline, "ramani iko wapi", language="sw")
    assert sw.message.startswith("Surveillance Map: Angalia ramani ya ufuatiliaji\nFungua:")


def test_links_are_absolute_for_whatsapp():
    app = AppData.from_dict({"url": "/surveillance", "services": []})
    assert app.with_base("", "https://site.example/").url == "https://site.example/surveillance"
    assert app.with_base("https://other.example/app/", "https://site.example").url == "https://other.example/app"
    assert app.with_base("", "").url == "/surveillance"
    absolute = AppData.from_dict({"url": "https://krcs.example/surveillance", "services": []})
    assert absolute.with_base("", "https://site.example").url == "https://krcs.example/surveillance"


def test_service_links_use_the_frappe_site():
    settings = Settings(source="file", frappe_url="https://site.example", knowledge_base_method="")
    p = ResponseSupportPipeline.from_settings(settings)
    p.reload()
    r = p.chat(ChatRequest("Where can I see the map?", SO, capabilities=ALL_CAPS))
    assert r.message.endswith("Open: https://site.example/surveillance/surveillance-map")


def test_app_block_from_frappe_overrides_bundled_file():
    app = AppData.from_dict(
        {
            "url": "https://krcs.example/surveillance/",
            "services": [
                {
                    "key": "reports",
                    "label": "Reports",
                    "path": "/reports",
                    "capability": "view_reports",
                    "description": "View case reports",
                }
            ],
            "regions": ["Nairobi"],
        }
    )
    assert app.link(app.services[0]) == "https://krcs.example/surveillance/reports"
    assert app.find_service("where are the reports") is app.services[0]
    assert app.find_service("reports") is None  # no navigation phrase


ROWS = [
    {"name": "RPT-001", "creation": "2026-10-01 09:00:00", "suspected_disease": "awd-cholera", "region": "Kisumu"},
    {"name": "RPT-002", "creation": "2026-10-03 09:00:00", "suspected_disease": "awd-cholera", "region": "Nairobi"},
    {"name": "RPT-003", "creation": "2026-09-20 09:00:00", "suspected_disease": "measles", "region": "Kisumu"},
    {"name": "RPT-004", "creation": "2026-10-04 09:00:00", "suspected_disease": None, "region": "Kisumu"},
]


def test_frappe_runs_and_fills_the_count(pipeline):
    r = ask(pipeline, "how many reports this month by region")
    total, groups = run_query(r.report_query.to_dict(), ROWS)
    assert total == 3 and groups == [("Kisumu", 2), ("Nairobi", 1)]
    filled = fill_count_message(r.message, total, groups)
    assert "by region:\nKisumu: 2\nNairobi: 1\nTotal: 3\n" in filled

    r = ask(pipeline, "how many cholera reports")
    assert fill_count_message(r.message, *run_query(r.report_query.to_dict(), ROWS)).startswith(
        "Case reports for Cholera / acute watery diarrhoea (AWD), all time: 2\n"
    )


@pytest.mark.parametrize(
    "query",
    [
        {"doctype": "User", "filters": []},
        {"doctype": "Case Report", "filters": [["phone_number", "=", "0700"]]},
        {"doctype": "Case Report", "filters": [["region", "like", "%"]]},
        {"doctype": "Case Report", "filters": [], "group_by": "reporter_name"},
    ],
)
def test_frappe_rejects_queries_outside_the_contract(query):
    with pytest.raises(QueryRejected):
        validate_query(query)


def test_api_returns_query_and_services(settings):
    from fastapi.testclient import TestClient

    from krcs_chatbot.api import create_app
    from krcs_chatbot.pipeline import ResponseSupportPipeline
    from krcs_chatbot.sources import FileCorpusSource

    p = ResponseSupportPipeline(
        settings, clock=lambda: date(2026, 10, 6), source=FileCorpusSource(settings.corpus_path, settings.aliases_path)
    )
    with TestClient(create_app(p, settings)) as c:
        body = {"message": "how many measles reports by channel", "roles": SO, "capabilities": ["view_reports"]}
        out = c.post("/chat", json=body).json()
        assert out["outcome"] == "count" and out["escalate"] is False
        assert out["query"]["group_by"] == "channel" and out["query"]["filters"] == [
            ["suspected_disease", "=", "measles"]
        ]

        out = c.post("/chat", json={"message": "where is the dashboard", "roles": SO}).json()
        assert out["outcome"] == "info" and out["query"] is None
        assert out["services"] == [
            {
                "key": "dashboard",
                "label": "Dashboard",
                "path": "/dashboard",
                "link": "/surveillance/dashboard",
                "description": "Overview of surveillance activity",
            }
        ]
