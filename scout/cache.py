"""A tiny SQLite key-value cache with expiry, used for Adzuna responses.

Re-running the same search (common while testing or demoing) costs zero API calls.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class DiskCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT, created REAL)"
            )
            self._conn.commit()

    @staticmethod
    def make_key(namespace: str, payload: dict[str, Any]) -> str:
        blob = json.dumps(payload, sort_keys=True, default=str)
        return f"{namespace}:{hashlib.sha256(blob.encode()).hexdigest()[:32]}"

    def get(self, key: str, max_age_s: float | None = None) -> Any | None:
        with self._lock:
            row = self._conn.execute("SELECT value, created FROM kv WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        value, created = row
        if max_age_s is not None and time.time() - created > max_age_s:
            return None
        return json.loads(value)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO kv (key, value, created) VALUES (?, ?, ?)",
                (key, json.dumps(value), time.time()),
            )
            self._conn.commit()
