"""Exchange rates for showing pay in the user's preferred currency.

All market figures are computed in the currency the postings are paid in; conversion is a
display extra on top of the salary band, labelled with the rate, its date and its source.
Rates are the European Central Bank reference rates served by frankfurter.dev (free, no key),
cached on disk for a day, so a pair costs at most one call per day.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import httpx

from .budget import BudgetExceeded, DailyCounter
from .cache import DiskCache
from .config import settings

log = logging.getLogger(__name__)

URL = "https://api.frankfurter.dev/v1/latest"
SOURCE = "ECB reference rate via frankfurter.dev"

_cache = DiskCache(settings.cache_dir / "fx_cache.sqlite")
_daily = DailyCounter(settings.cache_dir / "usage.json", "fx", 50)


@dataclass
class FxRate:
    base: str
    quote: str
    rate: float  # 1 base = rate quote
    date: str
    source: str = SOURCE


def get_rate(base: str, quote: str) -> Optional[FxRate]:
    """1 ``base`` in ``quote``, or None if no rate is available (the brief then skips conversion)."""
    base, quote = base.upper(), quote.upper()
    if base == quote:
        return None
    key = DiskCache.make_key("fx", {"base": base, "quote": quote})
    cached = _cache.get(key, max_age_s=24 * 3600)
    if cached:
        return FxRate(**cached)
    if settings.offline:
        return None
    try:
        _daily.take()
        resp = httpx.get(URL, params={"base": base, "symbols": quote}, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        rate = FxRate(base=base, quote=quote, rate=float(data["rates"][quote]), date=data["date"])
    except (BudgetExceeded, httpx.HTTPError, KeyError, ValueError) as exc:
        log.warning("No exchange rate for %s->%s: %s", base, quote, exc)
        return None
    _cache.set(key, rate.__dict__)
    return rate
