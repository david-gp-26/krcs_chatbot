"""Free-text extraction evaluation (AI/ML Design Spec §7.1).

Usage:
    python -m krcs_chatbot.extraction_eval [data/extraction_eval_dataset.jsonl] [--json] [--show-errors]

Metrics, per field and overall:
- autofill accuracy: of the values filled in (confidence >= 0.70), the share that match the label. This is the
  spec's ">= 85% field-level accuracy against ground truth": only filled-in values reach a Case Report unasked.
  A value filled in for a field the message does not state counts as wrong.
- coverage: of the labelled values, the share filled in correctly (the rest are asked as follow-up questions).
- report detection accuracy, and recall of the danger signs labelled (deaths, bleeding, ...).

Each line of the dataset: {id, language, text, is_report, expected: {field: value, ...}, danger?: [...]}. A
field labelled null must stay empty. Labels describe only what the message states. The bundled set is written
by the engineering team to exercise the rules; the spec's threshold must be confirmed on the 100-200 real
historical CHP messages (Data Checklist Item 1) once KRCS provides them.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

from .config import DATA_DIR, Settings
from .extraction import AUTOFILL_THRESHOLD, Extractor, Vocabulary, load_lexicon, words
from .model_extraction import ModelExtractor, ReplayExtractor
from .normalise import AliasData

TODAY = date(2026, 10, 23)  # the date the bundled labels assume
TARGET = 0.85  # AI/ML §7.1


def load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_vocabulary(path: Path) -> Vocabulary:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return Vocabulary(symptoms=raw["symptoms"], regions=raw["regions"], sub_counties=raw["sub_counties"])


def same(field: str, got, want) -> bool:
    if field == "symptoms":
        return set(got or []) == set(want or [])
    if field == "location_name":  # "Dagahaley, block 3" is "Dagahaley Block 3"; a part of the place counts
        g, w = " ".join(words(str(got))), " ".join(words(str(want)))
        return bool(g and w) and (w in g or g in w)
    return got == want


def evaluate(cases: list[dict], extractor: Extractor | ModelExtractor, vocab: Vocabulary, today: date = TODAY) -> dict:
    per = defaultdict(lambda: {"filled": 0, "correct": 0, "labelled": 0, "found": 0})
    by_lang = defaultdict(lambda: {"filled": 0, "correct": 0})
    report_ok = danger_want = danger_hit = 0
    errors = []
    latencies, used = [], "rules-1.0"
    for case in cases:
        r = extractor.extract(case["text"], vocab, today, case.get("language"))
        latencies.append(r.latency_ms)
        used = r.extractor
        if any(n.startswith("model unavailable") for n in r.notes):
            errors.append({"id": case["id"], "field": "(model)", "got": r.notes[-1], "want": "an answer"})
        expected = case.get("expected", {})
        report_ok += r.is_report == case["is_report"]
        for sign in case.get("danger", []):
            danger_want += 1
            danger_hit += sign in r.danger_signs
        for name, f in r.fields.items():
            if not f.autofill:
                continue
            ok = name in expected and expected[name] is not None and same(name, f.value, expected[name])
            per[name]["filled"] += 1
            per[name]["correct"] += ok
            by_lang[case.get("language", "?")]["filled"] += 1
            by_lang[case.get("language", "?")]["correct"] += ok
            if not ok:
                errors.append(
                    {"id": case["id"], "field": name, "got": f.value, "want": expected.get(name, "(not stated)")}
                )
        for name, want in expected.items():
            if want is None:
                continue
            per[name]["labelled"] += 1
            f = r.fields.get(name)
            if f and f.autofill and same(name, f.value, want):
                per[name]["found"] += 1
            elif not f or not f.autofill:
                errors.append(
                    {
                        "id": case["id"],
                        "field": name,
                        "got": None if not f else f"{f.value} ({f.confidence})",
                        "want": want,
                        "kind": "missed",
                    }
                )

    def pct(a, b):
        return round(100 * a / b, 1) if b else None

    filled = sum(v["filled"] for v in per.values())
    correct = sum(v["correct"] for v in per.values())
    labelled = sum(v["labelled"] for v in per.values())
    found = sum(v["found"] for v in per.values())
    return {
        "n_cases": len(cases),
        "extractor": used,
        "latency_ms_median": round(statistics.median(latencies), 1) if latencies else None,
        "latency_ms_max": round(max(latencies), 1) if latencies else None,
        "autofill_threshold": AUTOFILL_THRESHOLD,
        "target_pct": TARGET * 100,
        "autofill_accuracy_pct": pct(correct, filled),
        "coverage_pct": pct(found, labelled),
        "report_detection_pct": pct(report_ok, len(cases)),
        "danger_sign_recall_pct": pct(danger_hit, danger_want),
        "fields": {
            k: {
                "autofill_accuracy_pct": pct(v["correct"], v["filled"]),
                "coverage_pct": pct(v["found"], v["labelled"]),
                **v,
            }
            for k, v in sorted(per.items())
        },
        "languages": {
            k: {"autofill_accuracy_pct": pct(v["correct"], v["filled"]), **v} for k, v in sorted(by_lang.items())
        },
        "errors": errors,
        "meets_target": filled > 0 and correct / filled >= TARGET,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", nargs="?", default=str(DATA_DIR / "extraction_eval_dataset.jsonl"))
    parser.add_argument("--vocabulary", default=str(DATA_DIR / "extraction_vocabulary_demo.json"))
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    parser.add_argument("--show-errors", action="store_true")
    parser.add_argument("--model-url", help="model server, e.g. http://localhost:11434 with --model-api ollama")
    parser.add_argument("--model-api", default="openai", choices=["openai", "ollama", "anthropic"])
    parser.add_argument("--model-key", default="", help="API key; with --model-api anthropic, defaults to "
                        "$ANTHROPIC_API_KEY")  # fmt: skip
    parser.add_argument("--model", default="gemma3:4b")
    parser.add_argument("--model-timeout", type=float, default=120.0, help="seconds; generous, for CPU runs")
    parser.add_argument(
        "--replay",
        help="results JSON from the Kaggle notebook (v2+): re-run the merge on its saved raw answers for --model",
    )
    args = parser.parse_args(argv)
    s = Settings.from_env()
    extractor = Extractor(load_lexicon(s.lexicon_path), AliasData.load(s.aliases_path))
    if args.replay:
        raw = json.loads(Path(args.replay).read_text(encoding="utf-8"))["raw_answers"][args.model]
        extractor = ReplayExtractor(extractor, raw, args.model)
    elif args.model_url:
        key = args.model_key or (os.environ.get("ANTHROPIC_API_KEY", "") if args.model_api == "anthropic" else "")
        extractor = ModelExtractor(extractor, args.model_url, args.model, args.model_timeout, key, api=args.model_api)
    report = evaluate(load_cases(Path(args.dataset)), extractor, load_vocabulary(Path(args.vocabulary)))
    if args.json:
        print(json.dumps(report, indent=2, default=str))
        return 0 if report["meets_target"] else 1
    print(f"cases: {report['n_cases']}  threshold: {report['autofill_threshold']}  extractor: {report['extractor']}")
    print(f"latency: median {report['latency_ms_median']} ms, max {report['latency_ms_max']} ms")
    print(f"autofill accuracy: {report['autofill_accuracy_pct']}%  (target {report['target_pct']}%)")
    print(f"coverage (filled in correctly / labelled): {report['coverage_pct']}%")
    print(
        f"report detection: {report['report_detection_pct']}%  danger-sign recall: {report['danger_sign_recall_pct']}%"
    )
    print("per field:")
    for k, v in report["fields"].items():
        print(
            f"  {k:16} accuracy {v['autofill_accuracy_pct']}% ({v['correct']}/{v['filled']})  "
            f"coverage {v['coverage_pct']}% ({v['found']}/{v['labelled']})"
        )
    for k, v in report["languages"].items():
        print(f"  language {k}: accuracy {v['autofill_accuracy_pct']}% ({v['correct']}/{v['filled']})")
    if args.show_errors:
        for e in report["errors"]:
            print(f"  {e['id']:6} {e['field']:16} got {e['got']!r:40} want {e['want']!r} {e.get('kind', 'wrong')}")
    return 0 if report["meets_target"] else 1


if __name__ == "__main__":
    sys.exit(main())
