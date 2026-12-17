"""One chat call to a local open model (Qwen, Gemma) on Ollama or an OpenAI-compatible server (vLLM, llama.cpp),
or to Claude (api="anthropic") as a stand-in until the fine-tuned model is hosted.

Shared by triage.py and general_answer.py. Thinking is turned off on Ollama (Qwen3 otherwise reasons at length
first), and temperature is 0 so the same question gets the same answer.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import httpx


def _closed(schema):
    """Claude's structured outputs need `additionalProperties: false` on every object; add it where missing."""
    if isinstance(schema, dict):
        out = {k: _closed(v) for k, v in schema.items()}
        kinds = out.get("type")
        if (kinds == "object" or (isinstance(kinds, list) and "object" in kinds)) and "properties" in out:
            out.setdefault("additionalProperties", False)
        return out
    if isinstance(schema, list):
        return [_closed(v) for v in schema]
    return schema


ANTHROPIC_VERSION = "2023-06-01"  # the same API version Frappe's Knowledge Base (kb_claude.py) sends
# Current Claude models think first by default, and thinking counts toward max_tokens. The callers' caps (200 for an
# answer, 256 for triage) are sized for the reply alone, so Claude gets this much more; length is still checked after.
CLAUDE_THINKING_ROOM = 2048


def claude_chat(
    client: httpx.Client,
    url: str,
    model: str,
    api_key: str,
    timeout: float,
    system: str,
    user: str,
    schema: dict | None = None,
    max_tokens: int | None = None,
) -> str:
    """One call to Claude's Messages API, straight over HTTP (no SDK to install). A stand-in until the fine-tuned
    model is hosted (PLAN 4a/7f). URL: https://api.anthropic.com; key: an Anthropic API key.

    Low effort keeps it quick. No retry: a slow or failed call falls back to the rules inside the caller's timeout.
    A refusal raises, which the callers treat like any other model failure (rules alone).
    """
    output_config: dict = {"effort": "low"}
    if schema:
        output_config["format"] = {"type": "json_schema", "schema": _closed(schema)}
    body = {
        "model": model,
        "max_tokens": (max_tokens or 1024) + CLAUDE_THINKING_ROOM,
        "system": system,
        "messages": [{"role": "user", "content": user}],
        "output_config": output_config,
    }
    headers = {"x-api-key": api_key, "anthropic-version": ANTHROPIC_VERSION, "content-type": "application/json"}
    r = client.post(f"{(url or 'https://api.anthropic.com').rstrip('/')}/v1/messages", json=body, headers=headers,
                    timeout=timeout)  # fmt: skip
    if r.status_code != 200:
        # the error type only (e.g. authentication_error); the body can echo the message, which may hold patient text
        try:
            kind = r.json().get("error", {}).get("type") or ""
        except ValueError:
            kind = ""
        raise RuntimeError(f"Claude HTTP {r.status_code} {kind}".strip())
    out = r.json()
    if out.get("stop_reason") == "refusal":
        raise RuntimeError("Claude declined the request")
    text = "".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text").strip()
    if out.get("stop_reason") == "max_tokens":
        raise RuntimeError("Claude ran out of tokens" + ("" if text else " before answering"))
    return text


@dataclass
class ModelEndpoint:
    url: str
    model: str
    # "ollama" (/api/chat, URL = server root), "openai" (/chat/completions, URL ends in /v1) or "anthropic"
    # (Claude; URL https://api.anthropic.com, key = Anthropic API key)
    api: str = "ollama"
    timeout: float = 6.0
    api_key: str = ""
    client: httpx.Client = field(default_factory=httpx.Client)

    def chat(self, system: str, user: str, schema: dict | None = None, max_tokens: int | None = None) -> str:
        if self.api == "anthropic":
            return claude_chat(
                self.client, self.url, self.model, self.api_key, self.timeout, system, user, schema, max_tokens
            )
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        url = self.url.rstrip("/")
        if self.api == "ollama":
            options: dict = {"temperature": 0}
            if max_tokens:
                options["num_predict"] = max_tokens
            body: dict = {"model": self.model, "messages": messages, "stream": False, "think": False,
                          "options": options}  # fmt: skip
            if schema:
                body["format"] = schema
            r = self.client.post(f"{url}/api/chat", json=body, headers=headers, timeout=self.timeout)
            r.raise_for_status()
            content = r.json()["message"]["content"]
        else:
            body = {"model": self.model, "temperature": 0, "messages": messages}
            if max_tokens:
                body["max_tokens"] = max_tokens
            if schema:
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "reply", "schema": schema, "strict": True},
                }
            r = self.client.post(f"{url}/chat/completions", json=body, headers=headers, timeout=self.timeout)
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
        # a reasoning model that ignores think=false, or a server that wraps JSON in a code fence
        content = re.sub(r"<think>.*?</think>", "", content or "", flags=re.S).strip()
        return re.sub(r"^```(?:json)?\s*|\s*```$", "", content).strip()

    def chat_json(self, system: str, user: str, schema: dict, max_tokens: int = 256) -> dict:
        # Always capped: with a JSON grammar some models (Qwen3 on Ollama) can emit whitespace without end, and
        # without a cap the call only stops at the timeout.
        out = json.loads(self.chat(system, user, schema, max_tokens))
        if not isinstance(out, dict):
            raise ValueError("model answer is not an object")
        return out
