"""HTTP client for the internal retrieval service, as the demo's stand-in Frappe uses it."""

from __future__ import annotations

import requests

RETRYABLE_STATUS = {502, 503, 504}


class RetrievalServiceError(Exception):
    pass


class RetrievalClient:
    def __init__(
        self, base_url: str, token: str, timeout: float = 8.0, retries: int = 1, session: requests.Session | None = None
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.session = session or requests.Session()
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}

    def _post(self, path: str, payload: dict | None = None, retries: int | None = None) -> dict:
        attempts = 1 + (self.retries if retries is None else retries)
        last: Exception | None = None
        for _ in range(attempts):
            try:
                r = self.session.post(
                    f"{self.base_url}{path}", json=payload, headers=self.headers, timeout=self.timeout
                )
            except (requests.ConnectionError, requests.Timeout) as exc:
                last = exc
                continue
            if r.status_code in RETRYABLE_STATUS:
                last = RetrievalServiceError(f"{path} returned {r.status_code}")
                continue
            if r.status_code >= 400:
                raise RetrievalServiceError(f"{path} returned {r.status_code}: {r.text[:300]}")
            return r.json()
        raise RetrievalServiceError(f"{path} failed after {attempts} attempt(s): {last}")

    def chat(self, payload: dict) -> dict:
        return self._post("/chat", payload)

    def reload(self) -> dict:
        return self._post("/admin/reload", retries=0)
