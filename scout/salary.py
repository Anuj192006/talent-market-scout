"""Salary normalisation and statistics. Pure Python: every figure is reproducible.

Rules, in order:
1. Only postings that *disclose* pay count. Adzuna fills in an estimate when an ad has no
   salary (``salary_is_predicted``); estimates are excluded, otherwise "pay disclosure" and
   the median would be partly invented.
2. Each posting gets one point value: the midpoint of min/max, or whichever one is present.
3. The pay period is detected from the ad text ("per hour", "LPA", "per month"...), and
   otherwise from the size of the number for that currency; values are annualised.
4. Outliers are removed with a wide IQR fence (3 x IQR) so one typo cannot move the median.
"""

from __future__ import annotations

import re
import statistics
from typing import Literal, Optional

from pydantic import BaseModel

from .models import Posting

Period = Literal["hour", "day", "week", "month", "year"]

ANNUAL_FACTOR: dict[str, int] = {"hour": 2080, "day": 230, "week": 52, "month": 12, "year": 1}

# A period word only counts when it follows a number that IS this posting's salary
# ("Rs 40,000 per month" with salary_min 40,000; "12 LPA" with 1,200,000). Phrases like
# "9 hours a day" or "monthly reporting" elsewhere in the ad are therefore ignored.
_PHRASES: dict[Period, str] = {
    "hour": r"per\s*hour|an\s*hour|/\s*h(?:ou)?r\b|hourly|p/?h\b",
    "day": r"per\s*day|a\s*day\b|/\s*day\b|daily|p/?d\b",
    "week": r"per\s*week|a\s*week\b|/\s*w(?:ee)?k\b|weekly",
    "month": r"per\s*month|a\s*month\b|/\s*mo(?:nth)?\b|monthly|p\.?m\.?(?![a-z])",
    "year": r"per\s*annum|per\s*year|a\s*year\b|annual(?:ly)?|p\.?a\.?(?![a-z])|/\s*y(?:ea)?r\b|lpa\b|lakhs?\b",
}
_UNIT = {"k": 1_000, "l": 100_000, "lakh": 100_000, "lakhs": 100_000, "m": 1_000_000}
# group 1: the number, group 2: an optional unit (k, lakh, m), group 3: the period phrase
_HINTS: list[tuple[Period, re.Pattern]] = [
    (period, re.compile(rf"(\d[\d,]*(?:\.\d+)?)\s*(k|lakhs?|l|m)?(?![a-z])[^\d\n]{{0,20}}?({phrase})", re.I))
    for period, phrase in _PHRASES.items()
]

# Plausible annual pay for a full-time role, per currency. A conversion that lands outside
# this range is rejected (e.g. an annual figure misread as a daily rate).
_ANNUAL_RANGE: dict[str, tuple[float, float]] = {
    "USD": (10_000, 1_000_000), "CAD": (12_000, 1_200_000), "AUD": (15_000, 1_500_000),
    "NZD": (15_000, 1_500_000), "SGD": (12_000, 1_500_000), "GBP": (8_000, 800_000),
    "EUR": (8_000, 800_000), "CHF": (20_000, 1_000_000), "PLN": (25_000, 3_000_000),
    "INR": (100_000, 30_000_000), "BRL": (15_000, 3_000_000), "MXN": (50_000, 10_000_000),
    "ZAR": (40_000, 8_000_000),
}

# Upper bounds (local currency) for a value to be read as hourly / daily / monthly pay;
# anything above the monthly bound is treated as annual. Used only when the text has no hint.
_BANDS: dict[str, tuple[float, float, float]] = {
    "USD": (200, 1_500, 15_000),
    "CAD": (250, 2_000, 18_000),
    "AUD": (250, 2_000, 18_000),
    "NZD": (250, 2_000, 18_000),
    "SGD": (250, 2_000, 20_000),
    "GBP": (150, 1_200, 12_000),
    "EUR": (150, 1_200, 12_000),
    "CHF": (200, 1_500, 15_000),
    "PLN": (400, 3_000, 40_000),
    "INR": (1_000, 10_000, 200_000),  # Indian ads quote monthly pay or annual CTC
    "BRL": (500, 3_000, 60_000),  # Brazilian ads usually quote monthly pay
    "MXN": (1_000, 6_000, 150_000),
    "ZAR": (1_000, 6_000, 150_000),
}


class SalaryStats(BaseModel):
    currency: str
    period: Literal["year"] = "year"
    postings_considered: int  # relevant postings we looked at
    disclosed: int  # postings stating real pay (not an Adzuna estimate)
    share_disclosed: float  # disclosed / postings_considered
    excluded_estimates: int  # Adzuna-predicted salaries left out
    annualised_from_other_periods: int  # hourly/daily/monthly values converted to annual
    excluded_outliers: int
    excluded_implausible: int = 0  # values with no plausible annual reading (e.g. typos)
    used: int  # values behind the median / quartiles
    median: Optional[float] = None
    p25: Optional[float] = None
    p75: Optional[float] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    evidence_ids: list[str] = []  # postings whose pay is in the figures


def _text_period(posting: Posting) -> Optional[Period]:
    """Period stated next to a number that matches this posting's own salary figures."""
    targets = [v for v in (posting.salary_min, posting.salary_max, point_value(posting)) if v]
    text = f"{posting.title} {posting.description}"
    for period, pattern in _HINTS:
        for m in pattern.finditer(text):
            try:
                number = float(m.group(1).replace(",", ""))
            except ValueError:
                continue
            unit = (m.group(2) or "").lower()
            if not unit and m.group(3).lower().startswith(("lpa", "lakh")):
                unit = "lakh"  # "12 LPA" = 12 lakh per annum
            number *= _UNIT.get(unit, 1)
            if any(abs(number - t) <= 0.25 * t for t in targets):
                return period
    return None


def _magnitude_period(value: float, currency: str) -> Period:
    hour, day, month = _BANDS.get(currency, _BANDS["USD"])
    if value < hour:
        return "hour"
    if value < day:
        return "day"
    if value < month:
        return "month"
    return "year"


def plausible(annual: float, currency: str) -> bool:
    lo, hi = _ANNUAL_RANGE.get(currency, _ANNUAL_RANGE["USD"])
    return lo <= annual <= hi


def detect_period(posting: Posting, value: float, currency: str) -> tuple[Period, str]:
    """Return (period, how it was decided): the ad's own wording first, then the size of the number."""
    stated = _text_period(posting)
    if stated and plausible(value * ANNUAL_FACTOR[stated], currency):
        return stated, "text"
    return _magnitude_period(value, currency), "magnitude"


def point_value(p: Posting) -> Optional[float]:
    lo, hi = p.salary_min, p.salary_max
    if lo and hi:
        return (lo + hi) / 2
    return lo or hi or None


def annualised(p: Posting, currency: str) -> Optional[tuple[float, Period]]:
    """Annual value and the period it was converted from; None if no plausible reading exists."""
    value = point_value(p)
    if not value or value <= 0:
        return None
    period, _ = detect_period(p, value, currency)
    annual = value * ANNUAL_FACTOR[period]
    return (annual, period) if plausible(annual, currency) else None


def _quartiles(values: list[float]) -> tuple[float, float, float]:
    if len(values) == 1:
        return values[0], values[0], values[0]
    q1, q2, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return q1, q2, q3


def salary_stats(postings: list[Posting], currency: str) -> SalaryStats:
    estimates = sum(1 for p in postings if p.salary_is_predicted)
    real = [p for p in postings if not p.salary_is_predicted and point_value(p)]

    values: list[tuple[float, str]] = []
    converted = implausible = 0
    for p in real:
        result = annualised(p, currency)
        if result is None:
            implausible += 1
            continue
        annual, period = result
        converted += period != "year"
        values.append((annual, p.id))

    kept = values
    if len(values) >= 4:
        q1, _, q3 = _quartiles(sorted(v for v, _ in values))
        iqr = q3 - q1
        lo, hi = q1 - 3 * iqr, q3 + 3 * iqr
        kept = [(v, i) for v, i in values if lo <= v <= hi]

    stats = SalaryStats(
        currency=currency,
        postings_considered=len(postings),
        disclosed=len(real),
        share_disclosed=round(len(real) / len(postings), 3) if postings else 0.0,
        excluded_estimates=estimates,
        annualised_from_other_periods=converted,
        excluded_outliers=len(values) - len(kept),
        excluded_implausible=implausible,
        used=len(kept),
        evidence_ids=[i for _, i in kept],
    )
    if kept:
        nums = sorted(v for v, _ in kept)
        p25, median, p75 = _quartiles(nums)
        stats.median, stats.p25, stats.p75 = round(median), round(p25), round(p75)
        stats.minimum, stats.maximum = round(nums[0]), round(nums[-1])
    return stats
