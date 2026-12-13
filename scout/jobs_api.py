"""Adzuna jobs API client.

The only module that talks to the jobs API. Every call goes through, in order:
cache lookup -> daily cap -> minimum spacing -> HTTP with timeout -> bounded retries.
"""

from __future__ import annotations

import html
import logging
import re
import time
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from .budget import BudgetExceeded, DailyCounter, MinInterval
from .cache import DiskCache
from .config import settings
from .models import ADZUNA_COUNTRIES, Posting

log = logging.getLogger(__name__)

BASE_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
RESULTS_PER_PAGE = 50  # Adzuna maximum
MAX_ATTEMPTS = 3  # first try + 2 retries on 429 / 5xx / timeout

_TAG_RE = re.compile(r"<[^>]+>")


class JobsAPIError(RuntimeError):
    """A failure the agent can report in the brief instead of crashing."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind  # rate_limited | timeout | auth | bad_request | server | budget | offline | config


@dataclass
class SearchResult:
    postings: list[Posting]
    total_available: int | None
    from_cache: bool


# Shared across the process so parallel calls still respect one spacing / one daily cap.
_spacing = MinInterval(settings.adzuna_min_interval_s)
_daily = DailyCounter(settings.cache_dir / "usage.json", "adzuna", settings.adzuna_daily_cap)
_cache = DiskCache(settings.cache_dir / "adzuna_cache.sqlite")


def clean_url(url: str) -> str:
    """Drop tracking parameters from an ad link. Adzuna puts our app id in ``utm_source``;
    it must never reach a brief, the UI or the repo."""
    parts = urlsplit(url)
    query = [(k, v) for k, v in parse_qsl(parts.query) if not k.lower().startswith("utm_")]
    return urlunsplit(parts._replace(query=urlencode(query)))


def _clean(text: str | None) -> str:
    return html.unescape(_TAG_RE.sub("", text or "")).strip()


def _to_posting(raw: dict, matched_query: str) -> Posting:
    def num(v):
        try:
            return float(v) if v not in (None, "") else None
        except (TypeError, ValueError):
            return None

    return Posting(
        id=str(raw.get("id", "")),
        title=_clean(raw.get("title")) or "Untitled",
        company=_clean((raw.get("company") or {}).get("display_name")) or "Unknown",
        location=_clean((raw.get("location") or {}).get("display_name")),
        created=raw.get("created") or "",
        salary_min=num(raw.get("salary_min")),
        salary_max=num(raw.get("salary_max")),
        salary_is_predicted=str(raw.get("salary_is_predicted", "0")) == "1",
        contract_time=raw.get("contract_time"),
        contract_type=raw.get("contract_type"),
        category=(raw.get("category") or {}).get("label"),
        description=_clean(raw.get("description")),
        url=clean_url(raw.get("redirect_url") or ""),
        matched_query=matched_query,
    )


def _request(country_code: str, page: int, params: dict) -> tuple[dict, bool]:
    """One guarded Adzuna request: cache -> daily cap -> spacing -> HTTP -> bounded retries.

    Returns (json, from_cache). Raises ``JobsAPIError`` on any failure.
    """
    country_code = (country_code or "").lower()
    if country_code not in ADZUNA_COUNTRIES:
        raise JobsAPIError("bad_request", f"Country '{country_code}' is not covered by Adzuna.")
    if not (settings.adzuna_app_id and settings.adzuna_app_key):
        raise JobsAPIError("config", "ADZUNA_APP_ID / ADZUNA_APP_KEY are not set.")

    params = {**params, "content-type": "application/json"}
    cache_key = DiskCache.make_key("adzuna", {"country": country_code, "page": page, **params})
    cached = _cache.get(cache_key, max_age_s=settings.adzuna_cache_ttl_s)
    if cached is not None:
        return cached, True
    if settings.offline:
        raise JobsAPIError("offline", "Offline mode: this query is not in the local cache.")

    url = BASE_URL.format(country=country_code, page=page)
    auth = {"app_id": settings.adzuna_app_id, "app_key": settings.adzuna_app_key}
    last_error: JobsAPIError | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            _daily.take()
        except BudgetExceeded as exc:
            raise JobsAPIError("budget", str(exc)) from exc
        _spacing.wait()
        try:
            resp = httpx.get(url, params={**params, **auth}, timeout=settings.adzuna_timeout_s)
        except httpx.TimeoutException:
            last_error = JobsAPIError("timeout", f"Adzuna timed out after {settings.adzuna_timeout_s}s.")
        except httpx.HTTPError as exc:
            last_error = JobsAPIError("server", f"Network error: {type(exc).__name__}")
        else:
            if resp.status_code == 200:
                data = resp.json()
                _cache.set(cache_key, data)
                return data, False
            if resp.status_code in (401, 403):
                raise JobsAPIError("auth", "Adzuna rejected the credentials.")
            if resp.status_code == 400:
                raise JobsAPIError("bad_request", f"Adzuna rejected the query: {resp.text[:200]}")
            if resp.status_code == 429:
                last_error = JobsAPIError("rate_limited", "Adzuna rate limit hit.")
            else:
                last_error = JobsAPIError("server", f"Adzuna returned HTTP {resp.status_code}.")

        if attempt < MAX_ATTEMPTS:
            backoff = 2 ** attempt * settings.adzuna_min_interval_s  # 6s, 12s with defaults
            log.warning("Adzuna %s (attempt %d), retrying in %.0fs", last_error.kind, attempt, backoff)
            time.sleep(backoff)

    assert last_error is not None
    raise last_error


def search_adzuna(
    what: str,
    where: str,
    country_code: str,
    max_days_old: int = 30,
    page: int = 1,
    title_only: bool = True,
) -> SearchResult:
    """Fetch one page (up to 50) of postings."""
    params = {
        # title_only matches the keywords against the job title, not the whole ad text,
        # which removes most noise ("Software Engineer" otherwise returns Program Managers).
        ("title_only" if title_only else "what"): what,
        "where": where,
        "max_days_old": max_days_old,
        "results_per_page": RESULTS_PER_PAGE,
        "sort_by": "date",
    }
    data, from_cache = _request(country_code, page, params)
    return SearchResult(
        postings=[_to_posting(r, what) for r in data.get("results", [])],
        total_available=data.get("count"),
        from_cache=from_cache,
    )


@dataclass
class SkillCount:
    total: int  # ads with this title whose FULL text mentions the skill (Adzuna counts server-side)
    sample_ids: list[str]  # ids of up to 50 of those ads: the evidence
    from_cache: bool


def count_skill_mentions(title: str, skill: str, where: str, country_code: str, max_days_old: int) -> SkillCount:
    """How many ads with ``title`` in their title mention ``skill`` anywhere in the full ad text.

    Adzuna returns only a ~500 character snippet per ad, but its search runs over the whole ad,
    so this count sees requirements that the snippet cuts off.
    """
    params = {
        "title_only": title,
        "what_phrase": skill,
        "where": where,
        "max_days_old": max_days_old,
        "results_per_page": RESULTS_PER_PAGE,
        "sort_by": "date",
    }
    data, from_cache = _request(country_code, 1, params)
    return SkillCount(total=int(data.get("count") or 0),
                      sample_ids=[str(r.get("id")) for r in data.get("results", [])], from_cache=from_cache)
