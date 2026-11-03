"""Optional local JSONL debug log.

Frappe's Chatbot Query Log is the system of record: every /chat response carries a `trace`
that Frappe stores there. This file log is off by default and meant for local debugging.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class AuditLog:
    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lock = threading.Lock()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, **fields: Any) -> None:
        if self.path is None:
            return
        line = json.dumps({"ts": datetime.now(UTC).isoformat(), "event": event, **fields}, default=str)
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
