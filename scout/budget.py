"""Client-side rate limiting so the agent never over-hits the free API tiers.

Three guards, all thread-safe because LangGraph runs parallel branches in threads:

* ``TokenBucket``   - waits before an LLM call until the per-minute token budget allows it.
* ``MinInterval``   - spaces out HTTP calls (Adzuna) by a fixed minimum gap.
* ``DailyCounter``  - a hard daily cap persisted to disk, so restarts and test runs
                      all count against the same allowance.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import date
from pathlib import Path


class BudgetExceeded(RuntimeError):
    """Raised when a daily cap is reached; callers degrade gracefully instead of calling out."""


class TokenBucket:
    """Classic token bucket refilled continuously at ``per_minute / 60`` tokens per second."""

    def __init__(self, per_minute: int):
        self.capacity = float(per_minute)
        self.tokens = float(per_minute)
        self.rate = per_minute / 60.0
        self.updated = time.monotonic()
        self.lock = threading.Lock()

    def _refill(self) -> None:
        now = time.monotonic()
        self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
        self.updated = now

    def acquire(self, n: int) -> float:
        """Block until ``n`` tokens are available, then spend them. Returns seconds waited."""
        n = min(float(n), self.capacity)  # a single oversized call must still be able to run
        waited = 0.0
        while True:
            with self.lock:
                self._refill()
                if self.tokens >= n:
                    self.tokens -= n
                    return waited
                deficit = n - self.tokens
                sleep_for = deficit / self.rate
            time.sleep(sleep_for)
            waited += sleep_for

    def adjust(self, delta: int) -> None:
        """Correct the estimate once real usage is known (positive delta = we used more)."""
        with self.lock:
            self._refill()
            self.tokens = min(self.capacity, self.tokens - delta)


class MinInterval:
    """Guarantees at least ``seconds`` between consecutive calls."""

    def __init__(self, seconds: float):
        self.seconds = seconds
        self.last = 0.0
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            gap = time.monotonic() - self.last
            if gap < self.seconds:
                time.sleep(self.seconds - gap)
            self.last = time.monotonic()


class DailyCounter:
    """Counts calls per day in a small JSON file and refuses once ``cap`` is reached."""

    _file_lock = threading.Lock()

    def __init__(self, path: Path, name: str, cap: int):
        self.path = path
        self.name = name
        self.cap = cap

    def _load(self) -> dict:
        try:
            return json.loads(self.path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def used_today(self) -> int:
        return self._load().get(date.today().isoformat(), {}).get(self.name, 0)

    def take(self) -> int:
        """Record one call. Raises ``BudgetExceeded`` instead of exceeding the cap."""
        with self._file_lock:
            data = self._load()
            today = date.today().isoformat()
            data = {today: data.get(today, {})}  # keep only today's counts
            used = data[today].get(self.name, 0)
            if used >= self.cap:
                raise BudgetExceeded(f"Daily cap for {self.name} reached ({self.cap} calls).")
            data[today][self.name] = used + 1
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(data, indent=1))
            return used + 1
