"""Cheap, deterministic text matching used for dedupe and the "enough postings?" check."""

from __future__ import annotations

import re

from .models import Posting

_WORD = re.compile(r"[a-z0-9+#]+")
# Words that change seniority or format but not the profession itself.
_GENERIC = {
    "senior", "sr", "junior", "jr", "lead", "principal", "staff", "i", "ii", "iii", "iv",
    "associate", "trainee", "intern", "head", "of", "and", "the", "a", "remote", "hybrid",
}


def tokens(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _GENERIC}


def title_matches(title: str, variants: list[str]) -> bool:
    """True if the posting title contains every core word of at least one title variant.

    "Senior Data Analyst - SQL" matches "Data Analyst"; "Data Scientist" does not.
    """
    words = tokens(title)
    return any(tokens(v) and tokens(v) <= words for v in variants)


def fingerprint(p: Posting) -> tuple[str, str, str]:
    """Identity of an ad independent of its API id (the same ad is often re-posted)."""
    return (" ".join(sorted(tokens(p.title))), p.company.lower().strip(), p.location.lower().strip())


def pay_fingerprint(p: Posting) -> tuple | None:
    """The same ad cross-posted under different company names (agency vs. brand name) keeps its
    exact stated salary. Same title words + location + exact stated pay range = one ad.
    Postings without a stated (non-estimated) range are never merged by this rule."""
    if p.salary_is_predicted or p.salary_min is None or p.salary_max is None:
        return None
    return (" ".join(sorted(tokens(p.title))), p.location.lower().strip(), p.salary_min, p.salary_max)
