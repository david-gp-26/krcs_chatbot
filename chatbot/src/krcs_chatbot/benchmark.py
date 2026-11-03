"""Model benchmark (workplan Phase 2; AI/ML spec 7.8): every retriever / embedding / reranker combination
on the seed and hard evaluation sets, with the full pipeline (access filter, gate) in the loop.

Usage:
    python -m krcs_chatbot.benchmark                      # all configurations
    python -m krcs_chatbot.benchmark --only bm25 chroma-qwen3+qwen3rr
    python -m krcs_chatbot.benchmark --out var/benchmark.json   # saved after each configuration; re-runs skip done ones

Models download from Hugging Face on first use (about 9 GB for all of them). CPU only. Only the current
configuration's models are in memory (at most one embedder + one reranker, about 5 GB in float32).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .config import DATA_DIR, Settings
from .corpus import load_protocols
from .evaluation import load_eval, run
from .normalise import AliasData
from .pipeline import ResponseSupportPipeline

QWEN3_EMB = "Qwen/Qwen3-Embedding-0.6B"
E5 = "intfloat/multilingual-e5-large-instruct"
BGE_M3 = "BAAI/bge-m3"
QWEN3_RR = "Qwen/Qwen3-Reranker-0.6B"
BGE_RR = "BAAI/bge-reranker-v2-m3"


@dataclass(frozen=True)
class Config:
    name: str
    retriever: str  # "lexical" | "chroma-dense" | "chroma"
    embedder: str = ""
    reranker: str = ""


# Ordered so consecutive configurations share models where possible.
CONFIGS = [
    Config("bm25", "lexical"),
    Config("bm25+qwen3rr", "lexical", reranker=QWEN3_RR),
    Config("chroma-dense-qwen3", "chroma-dense", QWEN3_EMB),  # the spec's literal design: Qwen3 + Chroma
    Config("chroma-qwen3", "chroma", QWEN3_EMB),
    Config("chroma-qwen3+qwen3rr", "chroma", QWEN3_EMB, QWEN3_RR),
    Config("chroma-e5+qwen3rr", "chroma", E5, QWEN3_RR),
    Config("chroma-e5", "chroma", E5),
    Config("chroma-qwen3+bgerr", "chroma", QWEN3_EMB, BGE_RR),
    Config("chroma-bgem3", "chroma", BGE_M3),
]

EVAL_SETS = {"seed": DATA_DIR / "retrieval_eval_dataset.jsonl", "hard": DATA_DIR / "retrieval_eval_hard.jsonl"}
TODAY = date(2026, 10, 6)  # fixed, so results do not drift as review dates pass


class ModelCache:
    def __init__(self, device: str) -> None:
        self.device = device
        self._models: dict[str, object] = {}

    def embedder(self, name: str):
        from .retrieval.models import SentenceTransformerEmbedder

        if name not in self._models:
            self._models[name] = SentenceTransformerEmbedder(name, self.device)
        return self._models[name]

    def reranker(self, name: str):
        from .retrieval.models import make_reranker

        if name not in self._models:
            self._models[name] = make_reranker(name, self.device)
        return self._models[name]

    def release_except(self, keep: set[str]) -> None:
        import gc

        for name in [n for n in self._models if n not in keep]:
            del self._models[name]
        gc.collect()


def build(
    config: Config, cache: ModelCache, settings: Settings, records, aliases
) -> tuple[ResponseSupportPipeline, float]:
    factory = None
    if config.retriever.startswith("chroma"):
        from .retrieval.chroma import ChromaHybridRetriever

        embedder = cache.embedder(config.embedder)
        hybrid = config.retriever == "chroma"
        factory = lambda version: ChromaHybridRetriever(embedder, "", f"bench_{config.name}_{version}", hybrid=hybrid)
    reranker = cache.reranker(config.reranker) if config.reranker else None
    start = time.perf_counter()
    pipeline = ResponseSupportPipeline.from_records(
        records, aliases, settings, retriever_factory=factory, reranker=reranker, clock=lambda: TODAY
    )
    return pipeline, time.perf_counter() - start


def summary_row(name: str, reports: dict[str, dict], index_s: float) -> dict:
    seed, hard = reports["seed"], reports["hard"]
    return {
        "config": name,
        "seed_top1": seed["retrieval"]["top1_pct"],
        "seed_match": seed["retrieval"]["match_rate_pct"],
        "hard_top1": hard["retrieval"]["top1_pct"],
        "hard_recall3": hard["retrieval"]["recall_at_3_pct"],
        "hard_mrr": hard["retrieval"]["mrr"],
        "hard_match": hard["retrieval"]["match_rate_pct"],
        "hard_sw_top1": hard["by_language"].get("sw", {}).get("top1_pct"),
        "unsafe": max(seed["unsafe_wrong_answer_pct"], hard["unsafe_wrong_answer_pct"]),
        "offtopic_escalated": hard["expected_outcome_agreement_pct"],
        "leak_or_expired": max(
            seed["role_leakage_pct"], seed["expired_return_pct"], hard["role_leakage_pct"], hard["expired_return_pct"]
        ),
        "p50_ms": hard["latency_ms"]["p50"],
        "p95_ms": hard["latency_ms"]["p95"],
        "index_s": round(index_s, 1),
    }


COLUMNS = [
    ("config", "config", 22),
    ("seed_top1", "seed top1", 9),
    ("seed_match", "seed match", 10),
    ("hard_top1", "hard top1", 9),
    ("hard_recall3", "hard R@3", 8),
    ("hard_mrr", "hard MRR", 8),
    ("hard_match", "hard match", 10),
    ("hard_sw_top1", "sw top1", 7),
    ("unsafe", "unsafe", 6),
    ("offtopic_escalated", "off-topic esc", 13),
    ("p50_ms", "p50 ms", 8),
    ("p95_ms", "p95 ms", 8),
    ("index_s", "index s", 7),
]


def print_table(rows: list[dict]) -> None:
    print("  ".join(label.rjust(w) if i else label.ljust(w) for i, (_, label, w) in enumerate(COLUMNS)))
    for row in rows:
        print(
            "  ".join(str(row[key]).rjust(w) if i else str(row[key]).ljust(w) for i, (key, _, w) in enumerate(COLUMNS))
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="*", help="configuration names to run (default: all)")
    parser.add_argument("--out", help="write the full reports as JSON to this path")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    configs = [c for c in CONFIGS if not args.only or c.name in args.only]
    unknown = set(args.only or []) - {c.name for c in CONFIGS}
    if unknown:
        print(f"unknown configurations: {sorted(unknown)}; choose from {[c.name for c in CONFIGS]}", file=sys.stderr)
        return 2

    settings = Settings()
    settings.audit_log_path = ""
    records = load_protocols(settings.corpus_path)
    aliases = AliasData.load(settings.aliases_path)
    sets = {name: load_eval(path) for name, path in EVAL_SETS.items()}
    cache = ModelCache(args.device)

    out = Path(args.out) if args.out else None
    saved = json.loads(out.read_text(encoding="utf-8")) if out and out.exists() else {"summary": [], "full": {}}
    rows, full = saved["summary"], saved["full"]

    for config in configs:
        if config.name in full:
            print(f"[{config.name}] already in {out}, skipping", file=sys.stderr, flush=True)
            continue
        # Only this configuration's models stay in memory: reloading from disk takes ~30 s, while holding a
        # spare 2.4 GB model pushed a 16 GB laptop into swapping.
        cache.release_except({m for m in (config.embedder, config.reranker) if m})
        print(f"[{config.name}] building ...", file=sys.stderr, flush=True)
        pipeline, index_s = build(config, cache, settings, records, aliases)
        run(pipeline, sets["seed"][:3])  # warm-up, so first-call model initialisation is not timed
        reports = {name: run(pipeline, items)[0] for name, items in sets.items()}
        rows.append(summary_row(config.name, reports, index_s))
        full[config.name] = {"config": config.__dict__, "reports": reports}
        if hasattr(pipeline.index.retriever, "drop"):
            pipeline.index.retriever.drop()
        del pipeline  # it holds the models; release_except can only free them once this is gone
        if out:  # save after every configuration, so an interrupted run loses nothing
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"summary": rows, "full": full}, indent=2), encoding="utf-8")

    order = [c.name for c in CONFIGS]
    print_table(sorted(rows, key=lambda r: order.index(r["config"]) if r["config"] in order else len(order)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
