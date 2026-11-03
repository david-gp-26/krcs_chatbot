"""Running the service's Case Report count query (docs/frappe_interface.md §3a), as the demo's stand-in Frappe
does it. In the real app the query runs through frappe.get_list as the asking user, so Frappe's own
permissions decide which reports are counted; the demo counts in-memory rows instead.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable

DOCTYPE = "Case Report"
FILTER_FIELDS = {"suspected_disease", "region", "sub_county", "channel", "status", "severity", "signal_type"}
GROUP_FIELDS = FILTER_FIELDS
DATE_FIELDS = {"creation"}
EMPTY_LABEL = "-"


class QueryRejected(ValueError):
    pass


def validate_query(query: dict) -> None:
    """Accept only the fixed shape the service sends: never pass unchecked fields or operators to the database."""
    if query.get("doctype") != DOCTYPE:
        raise QueryRejected(f"doctype must be {DOCTYPE}")
    for f in query.get("filters") or []:
        if not (isinstance(f, list) and len(f) == 3):
            raise QueryRejected(f"bad filter {f!r}")
        field, op, value = f
        if field in FILTER_FIELDS and op == "=" and isinstance(value, str):
            continue
        if field in FILTER_FIELDS and op == "in" and isinstance(value, list) and all(isinstance(v, str) for v in value):
            continue
        if field in DATE_FIELDS and op == "between" and isinstance(value, list) and len(value) == 2:
            continue
        raise QueryRejected(f"filter not allowed: {f!r}")
    if query.get("group_by") not in (None, *GROUP_FIELDS):
        raise QueryRejected(f"group_by not allowed: {query.get('group_by')!r}")


def _matches(row: dict, filters: list[list]) -> bool:
    for field, op, value in filters:
        v = row.get(field)
        if op == "=" and v != value:
            return False
        if op == "in" and v not in value:
            return False
        if op == "between" and not (value[0] <= str(v)[:10] <= value[1]):
            return False
    return True


def run_query(query: dict, rows: Iterable[dict]) -> tuple[int, list[tuple[str, int]]]:
    """(total, [(group value, count)] largest first). Equivalent to frappe.get_list("Case Report",
    filters=query["filters"], fields=[group_by, "count(name) as count"], group_by=group_by)."""
    validate_query(query)
    hits = [r for r in rows if _matches(r, query.get("filters") or [])]
    group = query.get("group_by")
    groups = Counter((r.get(group) or "") for r in hits).most_common() if group else []
    return len(hits), groups


def fill_count_message(
    message: str, total: int, groups: list[tuple[str, int]], label: Callable[[str], str] = lambda v: v
) -> str:
    """Replace {count} and {rows} in the service's fixed message. Plain replace, not str.format: labels may
    contain braces. label() turns a stored value into its display name (e.g. disease key -> disease_name)."""
    rows = "\n".join(f"{label(v) if v else EMPTY_LABEL}: {n}" for v, n in groups) or EMPTY_LABEL
    return message.replace("{rows}", rows).replace("{count}", str(total))
