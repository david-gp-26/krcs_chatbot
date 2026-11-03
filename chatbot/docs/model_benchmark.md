# Retrieval model benchmark

**Date:** 2026-10-08 · **Hardware:** Intel i5-10210U laptop CPU (4 cores, 15 W), 16 GB RAM, no GPU
**Command:** `python -m krcs_chatbot.benchmark --out var/benchmark.json`
**Corpus:** 79 records: case definitions for 10 diseases from the MoH summary; everything else is placeholder

## Question

The AI/ML spec (§7.8) names **Qwen3 for query matching, with Chroma** as the vector store. The brief was to
implement that, and to use any free model that gives a **significant** improvement over it.

## Candidates (all free: Apache 2.0 or MIT)

| Role | Model |
|---|---|
| Embedding (spec) | `Qwen/Qwen3-Embedding-0.6B` |
| Embedding | `intfloat/multilingual-e5-large-instruct`, `BAAI/bge-m3` |
| Reranker | `Qwen/Qwen3-Reranker-0.6B` (strongest small open reranker on public multilingual benchmarks), `BAAI/bge-reranker-v2-m3` |
| Baseline | BM25 with alias/stage matching (no model) |

AfriE5, which is tuned for African languages, was considered, but its weights do not appear to be public.

## Results

Two evaluation sets, full pipeline in the loop (access filter, confidence gate):

- **seed:** 56 questions from the original set. Every configuration scores 100%.
- **hard:** 49 questions: paraphrases, symptoms only, Kiswahili, misspellings, code-switching, off-topic.

| Configuration | Hard top-1 | Hard R@3 | Hard MRR | Kiswahili top-1 | Unsafe answers | Off-topic escalated | p50 / p95 latency |
|---|---|---|---|---|---|---|---|
| **BM25** | **85.7%** | 88.1% | 0.875 | **91.7%** | 0 | 100% | **9 / 13 ms** |
| Chroma, Qwen3 dense only (spec as written) | 76.2% | 78.6% | 0.787 | 50.0% | 0 | 100% | 773 / 1342 ms |
| Chroma, Qwen3 + BM25 hybrid | 85.7% | 88.1% | 0.875 | 91.7% | 0 | 100% | 750 / 1275 ms |
| Chroma, multilingual-e5 hybrid | 85.7% | 88.1% | 0.875 | 91.7% | 0 | 100% | 344 / 633 ms |
| Chroma, BGE-M3 hybrid | 85.7% | **90.5%** | **0.883** | 83.3% | 0 | 100% | 348 / 670 ms |
| BM25 + Qwen3 reranker | 73.8% | 78.6% | 0.762 | 50.0% | 0 | 100% | 4.5 / 10.0 s |
| Chroma Qwen3 hybrid + Qwen3 reranker | 73.8% | 78.6% | 0.762 | 50.0% | 0 | 100% | 6.1 / 9.1 s |
| Chroma e5 hybrid + Qwen3 reranker | 76.2% | 81.0% | 0.786 | 58.3% | 0 | 100% | 5.1 / 8.2 s |
| Chroma Qwen3 hybrid + BGE reranker | 73.8% | 76.2% | 0.751 | 41.7% | 0 | 100% | 2.5 / 5.7 s |

The correct-answer rate on the hard set is 47.6% for every configuration. The gate answers directly only when
it recognises both the disease and the stage; otherwise it asks a clarifying question (e.g. for symptom-only
messages), and none of the models changes those decisions.

An earlier run on the vocabulary before the stage-phrase additions (`var/benchmark-before-vocabulary.json`) gave
the same picture: BM25 55.8% top-1 vs 53.5% for Qwen3 dense, and rerankers below BM25.

## Decision

**No model gives a significant improvement, so BM25 stays the default.** All the code remains available for
re-testing on field data:

- **Qwen3 + Chroma (the spec's design) is implemented**: `KRCS_RETRIEVER=chroma`, with Qwen3-Embedding-0.6B as
  the default embedding. Dense-only Qwen3 is 9.5 points worse than BM25, and twice as weak in Kiswahili. The
  hybrid matches BM25 but adds ~0.75 s per question and ~2.5 GB RAM.
- **multilingual-e5 or BGE-M3** are the better embedding choices if the semantic tier is enabled: same accuracy
  as the Qwen3 hybrid at half the latency. BGE-M3 has the best top-3 recall but is weaker in Kiswahili.
- **Do not enable rerankers.** Every reranker configuration lowered accuracy, especially in Kiswahili (down to
  42–58%), and cost 2.5–10 s per uncertain question on this CPU. In the first run a reranker also produced
  confident wrong answers; the gate now prevents that (below), but the accuracy loss remains.

## Caveats

1. **The hard set favours BM25.** The stage phrases and Kiswahili symptom terms were added after looking at
   which hard-set questions failed, so BM25's 85.7% is partly tuned to these 49 questions. Embeddings may help
   more on genuinely new phrasing. **Re-run this benchmark on 300–500 real CHP/officer questions (Phase 1)**,
   split into a tuning half and a held-out half, before deciding the production tier.
2. **The corpus is mostly placeholder text.** Only the 10 case definitions have real content. Semantic models
   have little to match against until the other protocols are approved and loaded.
3. **The latency figures are from a 15 W laptop CPU.** A server CPU is typically 3–6× faster. The model tiers
   would then be ~100–250 ms per question without a reranker, which is acceptable for WhatsApp, but they still
   would not beat BM25 on this data.

## Safety changes from this work

- **Rerankers cannot create answers.** `gate.decide(allow_answer=False)`: when only the reranker made a match
  confident, the user is asked "Did you mean …?" instead. Without this, `bm25+qwen3rr` answered "surua" (which
  must clarify) and gave a wrong protocol for "nimpeleke wapi mgonjwa wa kipindupindu".
- **Rerank only uncertain questions.** With `KRCS_RERANK_WHEN=uncertain` (the default), confident answers never
  reach the reranker.
- **Calibrated dense scores.** Raw cosine similarity is not comparable across models. Each Chroma index maps it
  to [0, 1] between an off-topic floor and an on-target ceiling, so off-topic questions still escalate (100% in
  every configuration).
- **float32 weights on CPU.** Qwen3 checkpoints default to bfloat16, which ran 3–7× slower on this CPU.

## Reproducing

```bash
pip install -e ".[hybrid]"                     # chromadb, sentence-transformers, transformers, torch
python -m krcs_chatbot.benchmark --out var/benchmark.json
python -m krcs_chatbot.benchmark --only bm25 chroma-e5   # a subset
```

Models download from Hugging Face on first use (~9 GB in total). Only the current configuration's models are
kept in memory (≤ ~5 GB); results are saved after each configuration, and a re-run skips configurations that
are already saved.
