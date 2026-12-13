"""Long-term memory: a LangGraph Store that remembers a user across runs.

The checkpointer remembers ONE run (a thread: its state, its pauses). The Store remembers the
USER across threads. Nodes reach it through ``runtime.store``; the user id comes from the run
context (``ScoutContext.user_id``), so two people never see each other's preferences.

Layout (namespace -> key -> value):
    ("users", <user_id>, "preferences") -> "settings"   -> {"currency": "USD"}
    ("users", <user_id>, "history")     -> <thread_id>  -> {"request": ..., "outlook": ..., ...}

The store is a SQLite file, so preferences survive restarts of the CLI and of the web app.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Optional

from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore

from .config import settings
from .models import ADZUNA_COUNTRIES

PREFS_KEY = "settings"

# Currencies we can show pay in: every currency the jobs API reports salaries in.
CURRENCIES = sorted({cur for _, cur in ADZUNA_COUNTRIES.values()})

# How a user may name a currency in free text. The LLM proposes a currency; Python only
# accepts it if the user's own words mention it (the LLM must not invent a preference).
_CURRENCY_WORDS = {
    "USD": r"usd|us\$|\$|dollars?",
    "GBP": r"gbp|£|pounds?|sterling",
    "EUR": r"eur|€|euros?",
    "INR": r"inr|₹|rupees?|lakhs?|lpa",
    "AUD": r"aud|a\$|australian dollars?",
    "CAD": r"cad|c\$|canadian dollars?",
    "NZD": r"nzd|nz\$",
    "SGD": r"sgd|s\$",
    "CHF": r"chf|swiss francs?",
    "BRL": r"brl|r\$|reais",
    "MXN": r"mxn|pesos?",
    "PLN": r"pln|zloty|złoty",
    "ZAR": r"zar|rand",
}


def _ns(user_id: str, kind: str) -> tuple[str, ...]:
    return ("users", user_id or "local", kind)


def open_store(path: Optional[Path] = None) -> SqliteStore:
    """A store backed by a SQLite file (created on first use)."""
    path = Path(path or settings.cache_dir / "memory.sqlite")
    path.parent.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False: graph nodes run in worker threads; SqliteStore serialises access.
    conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
    store = SqliteStore(conn)
    store.setup()
    return store


def get_preferences(store: Optional[BaseStore], user_id: str) -> dict:
    if store is None:
        return {}
    item = store.get(_ns(user_id, "preferences"), PREFS_KEY)
    return dict(item.value) if item else {}


def save_preferences(store: Optional[BaseStore], user_id: str, **changes) -> dict:
    """Merge ``changes`` into the saved preferences; a value of None removes that preference."""
    if store is None:
        return {}
    prefs = get_preferences(store, user_id)
    for key, value in changes.items():
        if value is None:
            prefs.pop(key, None)
        else:
            prefs[key] = value
    store.put(_ns(user_id, "preferences"), PREFS_KEY, prefs)
    return prefs


def record_run(store: Optional[BaseStore], user_id: str, thread_id: str, summary: dict) -> None:
    if store is not None:
        store.put(_ns(user_id, "history"), thread_id, summary)


def recent_runs(store: Optional[BaseStore], user_id: str, limit: int = 5) -> list[dict]:
    if store is None:
        return []
    items = store.search(_ns(user_id, "history"), limit=100)
    items.sort(key=lambda it: it.updated_at, reverse=True)
    return [it.value for it in items[:limit]]


def currency_mentioned(text: str, currency: str) -> bool:
    """True if ``text`` names ``currency`` (by code, symbol or common name)."""
    pattern = _CURRENCY_WORDS.get(currency.upper(), re.escape(currency.lower()))
    # Not part of a longer word: "eur" must not match "europe", "rand" must not match "brand".
    return re.search(rf"(?<![a-z])(?:{pattern})(?![a-z])", text.lower()) is not None
