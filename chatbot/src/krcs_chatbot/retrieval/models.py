"""Embedding and reranking model adapters (workplan 3.1; AI/ML spec 7.8).

Heavy dependencies are imported lazily so the service and tests run without them.
Benchmarked in krcs_chatbot.benchmark:
  embeddings: Qwen/Qwen3-Embedding-0.6B (spec 7.8), intfloat/multilingual-e5-large-instruct, BAAI/bge-m3
  rerankers:  Qwen/Qwen3-Reranker-0.6B, BAAI/bge-reranker-v2-m3
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Sequence
from typing import Protocol

from ..normalise import tokenize
from .base import Candidate

# Task description given to instruction-tuned models, in the form each model was trained on.
TASK = "Given a question from a community or facility health worker, retrieve the response protocol that answers it"

# Query prefixes by model family. Documents are embedded without a prefix.
QUERY_PROMPTS = {
    "qwen3-embedding": f"Instruct: {TASK}\nQuery:",
    "multilingual-e5-large-instruct": f"Instruct: {TASK}\nQuery: ",
}


def cpu_safe_kwargs(device: str) -> dict:
    """Load weights as float32 on CPU. Qwen3 checkpoints default to bfloat16, which most CPUs run
    3-7x slower than float32 (measured: 1.3 s vs 0.2 s per query embedding)."""
    if device != "cpu":
        return {}
    import torch

    return {"dtype": torch.float32}


def query_prompt_for(model_name: str) -> str | None:
    name = model_name.lower()
    return next((p for family, p in QUERY_PROMPTS.items() if family in name), None)


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    """Qwen3-Embedding, multilingual-e5-instruct and BGE-M3 (dense output) through sentence-transformers."""

    def __init__(self, model_name: str, device: str = "cpu", query_prompt: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device, model_kwargs=cpu_safe_kwargs(device))
        self.dim = self.model.get_sentence_embedding_dimension()
        self.query_prompt = query_prompt if query_prompt is not None else query_prompt_for(model_name)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self.model.encode(list(texts), normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_queries([text])[0]

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return self.model.encode(list(texts), prompt=self.query_prompt, normalize_embeddings=True).tolist()


class HashingEmbedder:
    """Deterministic bag-of-words hashing embedder. Test and smoke-run use only - not semantic."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in tokenize(text):
            v[zlib.crc32(tok.encode()) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[Candidate], texts: dict[str, str]) -> list[Candidate]: ...


class NoopReranker:
    def rerank(self, query: str, candidates: list[Candidate], texts: dict[str, str]) -> list[Candidate]:
        return candidates


def _rescored(candidates: list[Candidate], scores: Sequence[float], top_n: int) -> list[Candidate]:
    """Replace model_score with the reranker's [0, 1] relevance. Candidates past top_n are dropped:
    they were not scored, and an unscored retrieval score is not comparable with a reranker score."""
    out = [Candidate(c.record, float(s)) for c, s in zip(candidates[:top_n], scores, strict=True)]
    out.sort(key=lambda c: c.model_score, reverse=True)
    return out


class CrossEncoderReranker:
    """sentence-transformers CrossEncoder (e.g. BAAI/bge-reranker-v2-m3). Scores become model_score in [0, 1]."""

    def __init__(self, model_name: str, device: str = "cpu", top_n: int = 5) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device=device, model_kwargs=cpu_safe_kwargs(device))
        self.top_n = top_n

    def rerank(self, query: str, candidates: list[Candidate], texts: dict[str, str]) -> list[Candidate]:
        if not candidates:
            return candidates
        head = candidates[: self.top_n]
        raw = [float(s) for s in self.model.predict([(query, texts[c.record.key]) for c in head])]
        if any(s < 0 or s > 1 for s in raw):
            raw = [1 / (1 + math.exp(-s)) for s in raw]
        return _rescored(candidates, raw, self.top_n)


class Qwen3Reranker:
    """Qwen3-Reranker: a causal LM asked whether the document answers the query; relevance = P("yes").

    Prompt format from the model card (Qwen/Qwen3-Reranker-0.6B).
    """

    PREFIX = (
        "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
        'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    )
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(
        self, model_name: str = "Qwen/Qwen3-Reranker-0.6B", device: str = "cpu", top_n: int = 5, max_length: int = 384
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **cpu_safe_kwargs(device)).to(device).eval()
        self.device = device
        self.yes_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.no_id = self.tokenizer.convert_tokens_to_ids("no")
        self._head = self.model.lm_head.weight[[self.no_id, self.yes_id]].detach().clone()
        self.top_n = top_n
        self.max_length = max_length

    def scores(self, query: str, docs: Sequence[str]) -> list[float]:
        prompts = [f"{self.PREFIX}<Instruct>: {TASK}\n<Query>: {query}\n<Document>: {d}{self.SUFFIX}" for d in docs]
        inputs = self.tokenizer(
            prompts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        ).to(self.device)
        with self._torch.inference_mode():
            # Only the last position's "no"/"yes" logits are needed: run the backbone and project onto those two
            # rows of the output layer instead of the full ~151k-token vocabulary at every position.
            hidden = self.model.model(**inputs, use_cache=False).last_hidden_state[:, -1, :]
            pair = hidden @ self._head.T
        return pair.softmax(dim=1)[:, 1].tolist()

    def rerank(self, query: str, candidates: list[Candidate], texts: dict[str, str]) -> list[Candidate]:
        if not candidates:
            return candidates
        head = candidates[: self.top_n]
        return _rescored(candidates, self.scores(query, [texts[c.record.key] for c in head]), self.top_n)


def make_reranker(model_name: str, device: str = "cpu", top_n: int = 5) -> Reranker:
    if not model_name:
        return NoopReranker()
    if "qwen3-reranker" in model_name.lower():
        return Qwen3Reranker(model_name, device, top_n)
    return CrossEncoderReranker(model_name, device, top_n)
