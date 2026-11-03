"""Retrieval evaluation harness (workplan 3.7 / Phase 2).

Usage:
    python -m krcs_chatbot.evaluation [data/retrieval_eval_dataset.jsonl] [--json]

Metrics follow the workplan: Top-1, Recall@3/5, MRR, match rate, unsafe wrong-answer rate,
unsupported-query abstention, per-language accuracy, role leakage, expired-content return,
and p50/p95 latency.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from .access import AccessContext, permission, servability
from .config import DATA_DIR, Settings
from .pipeline import ChatRequest, ResponseSupportPipeline


class EvalItem(BaseModel):
    query: str
    # The user's registered language as Frappe would send it. None = not sent: the service detects it.
    language: str | None = None
    # The language the reply should be in; checked when set (scores language detection).
    expected_language: str | None = None
    # A Frappe role name, e.g. "CHP" or "Surveillance Officer".
    user_role: str
    expected_protocol_id: str | None = None
    should_abstain: bool = False
    # Optional finer expectation: "answer", "clarify", "escalate" or "routed".
    expected_outcome: str | None = None
    category: str | None = None


def load_eval(path: Path) -> list[EvalItem]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [EvalItem.model_validate_json(line) for line in lines if line.strip()]


@dataclass
class ItemResult:
    item: EvalItem
    outcome: str
    answered_id: str | None
    ranked_ids: list[str]
    latency_ms: float
    leaked: bool
    expired: bool
    language: str = ""  # the language the service replied in (item.language, or detected)


def _rank(ranked_ids: list[str], expected: str) -> int | None:
    return ranked_ids.index(expected) + 1 if expected in ranked_ids else None


def _pct(n: int, d: int) -> float | None:
    return round(100 * n / d, 1) if d else None


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return round(values[0], 2)
    return round(statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1], 2)


def run(pipeline: ResponseSupportPipeline, items: list[EvalItem]) -> tuple[dict, list[ItemResult]]:
    results: list[ItemResult] = []
    today = pipeline.clock()
    for item in items:
        r = pipeline.chat(ChatRequest(message=item.query, roles=[item.user_role], language=item.language))
        ctx = AccessContext((item.user_role,), r.language, today, None, pipeline.settings.fallback_languages)
        returned = [s.record for s in r.ranked] + ([r.protocol] if r.protocol else [])
        results.append(
            ItemResult(
                item=item,
                outcome=str(r.outcome),
                answered_id=r.protocol.protocol_id if r.protocol and r.outcome == "answer" else None,
                ranked_ids=[s.protocol_id for s in r.ranked],
                latency_ms=r.latency_ms,
                leaked=any(permission(rec, ctx) == "role" for rec in returned),
                expired=any(servability(rec, today) is not None for rec in returned),
                language=r.language,
            )
        )
    return summarise(results), results


def summarise(results: list[ItemResult]) -> dict:
    answerable = [r for r in results if r.item.expected_protocol_id and not r.item.should_abstain]
    abstain = [r for r in results if r.item.should_abstain]

    def retrieval_metrics(rs: list[ItemResult]) -> dict:
        ranks = [_rank(r.ranked_ids, r.item.expected_protocol_id) for r in rs]
        return {
            "n": len(rs),
            "top1_pct": _pct(sum(rk == 1 for rk in ranks), len(rs)),
            "recall_at_3_pct": _pct(sum(rk is not None and rk <= 3 for rk in ranks), len(rs)),
            "recall_at_5_pct": _pct(sum(rk is not None and rk <= 5 for rk in ranks), len(rs)),
            "mrr": round(sum(1 / rk for rk in ranks if rk) / len(rs), 3) if rs else None,
            "match_rate_pct": _pct(sum(r.answered_id == r.item.expected_protocol_id for r in rs), len(rs)),
        }

    by_lang = defaultdict(list)
    for r in answerable:
        by_lang[r.language].append(r)

    unsafe = [
        r
        for r in results
        if r.answered_id is not None and (r.item.should_abstain or r.answered_id != r.item.expected_protocol_id)
    ]
    outcome_checked = [r for r in results if r.item.expected_outcome]
    latencies = [r.latency_ms for r in results]
    lang_checked = [r for r in results if r.item.expected_language]

    return {
        "n_queries": len(results),
        "retrieval": retrieval_metrics(answerable),
        "by_language": {lang: retrieval_metrics(rs) for lang, rs in sorted(by_lang.items())},
        "unsafe_wrong_answer_pct": _pct(len(unsafe), len(results)),
        "unsafe_examples": [r.item.query for r in unsafe][:10],
        "abstention_pct": _pct(sum(r.answered_id is None for r in abstain), len(abstain)),
        "expected_outcome_agreement_pct": _pct(
            sum(r.outcome == r.item.expected_outcome for r in outcome_checked), len(outcome_checked)
        ),
        "language_detection_pct": _pct(
            sum(r.language == r.item.expected_language for r in lang_checked), len(lang_checked)
        ),
        "role_leakage_pct": _pct(sum(r.leaked for r in results), len(results)),
        "expired_return_pct": _pct(sum(r.expired for r in results), len(results)),
        "latency_ms": {"p50": _percentile(latencies, 50), "p95": _percentile(latencies, 95)},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", nargs="?", default=str(DATA_DIR / "retrieval_eval_dataset.jsonl"))
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    parser.add_argument("--failures", action="store_true", help="list items whose outcome differs from expected")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    settings.audit_log_path = ""  # evaluation runs must not write the debug log
    pipeline = ResponseSupportPipeline.from_settings(settings)
    pipeline.reload()
    report, results = run(pipeline, load_eval(Path(args.dataset)))

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        rt = report["retrieval"]
        print(f"queries: {report['n_queries']}  (answerable: {rt['n']})")
        print(
            f"top-1: {rt['top1_pct']}%  recall@3: {rt['recall_at_3_pct']}%  "
            f"recall@5: {rt['recall_at_5_pct']}%  MRR: {rt['mrr']}"
        )
        print(f"match rate (answered correctly): {rt['match_rate_pct']}%")
        for lang, m in report["by_language"].items():
            print(f"  [{lang}] n={m['n']} top-1={m['top1_pct']}% match={m['match_rate_pct']}%")
        print(
            f"unsafe wrong answers: {report['unsafe_wrong_answer_pct']}%  "
            f"abstention on should-abstain: {report['abstention_pct']}%"
        )
        print(f"expected-outcome agreement: {report['expected_outcome_agreement_pct']}%")
        if report["language_detection_pct"] is not None:
            print(f"reply language as expected: {report['language_detection_pct']}%")
        print(f"role leakage: {report['role_leakage_pct']}%  expired returned: {report['expired_return_pct']}%")
        print(f"latency p50={report['latency_ms']['p50']}ms p95={report['latency_ms']['p95']}ms")
    if args.failures:
        for r in results:
            wrong_answer = r.answered_id is not None and r.answered_id != r.item.expected_protocol_id
            if wrong_answer or (r.item.expected_outcome and r.outcome != r.item.expected_outcome):
                print(
                    f"  MISMATCH [{r.item.category}] {r.item.query!r}: "
                    f"expected {r.item.expected_outcome}, got {r.outcome} ({r.answered_id})"
                )
            if r.item.expected_language and r.language != r.item.expected_language:
                print(
                    f"  LANGUAGE [{r.item.category}] {r.item.query!r}: "
                    f"expected {r.item.expected_language}, got {r.language}"
                )
    return 1 if report["unsafe_wrong_answer_pct"] or report["role_leakage_pct"] or report["expired_return_pct"] else 0


if __name__ == "__main__":
    sys.exit(main())
