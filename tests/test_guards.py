"""Rate limiting, caps and dedupe helpers."""

import time

import pytest

from scout.budget import BudgetExceeded, DailyCounter, TokenBucket
from scout.matching import fingerprint, title_matches
from scout.models import Posting


def test_token_bucket_waits_instead_of_overspending():
    bucket = TokenBucket(per_minute=600)  # 10 tokens per second
    assert bucket.acquire(600) == 0  # full bucket: no wait
    start = time.monotonic()
    bucket.acquire(5)  # empty bucket: must wait ~0.5s
    assert time.monotonic() - start >= 0.4


def test_daily_counter_refuses_past_cap(tmp_path):
    counter = DailyCounter(tmp_path / "usage.json", "adzuna", cap=2)
    counter.take()
    counter.take()
    with pytest.raises(BudgetExceeded):
        counter.take()
    # Persisted: a new process (new object) sees the same count.
    assert DailyCounter(tmp_path / "usage.json", "adzuna", cap=2).used_today() == 2


@pytest.mark.parametrize("title,expected", [
    ("Senior Data Analyst - SQL", True),
    ("Data Analyst II", True),
    ("Data Scientist", False),
    ("Business Analyst", False),
])
def test_title_matches(title, expected):
    assert title_matches(title, ["Data Analyst"]) is expected


def test_fingerprint_ignores_case_and_spacing():
    a = Posting(id="1", title="Senior Data Analyst", company="Acme", location="Pune")
    b = Posting(id="2", title="senior  data analyst", company="ACME ", location="pune")
    assert fingerprint(a) == fingerprint(b)


def test_ad_links_lose_tracking_parameters():
    from scout.jobs_api import clean_url

    url = "https://www.adzuna.in/details/6001461608?utm_medium=api&utm_source=abc123&se=x"
    assert clean_url(url) == "https://www.adzuna.in/details/6001461608?se=x"
    assert clean_url("https://www.adzuna.in/details/1?utm_source=abc") == "https://www.adzuna.in/details/1"
