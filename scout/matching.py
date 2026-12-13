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


def is_exact_title(title: str, variants: list[str]) -> bool:
    """True if the title IS one of the variants, give or take seniority words and levels:
    "Sr. Data Analyst" and "Data Analyst II" are exactly "Data Analyst"; "Data Management
    Analyst" is not."""
    words = tokens(title)
    return any(tokens(v) and tokens(v) == words for v in variants)


# Spellings of the same seniority, so "Sr. Data Analyst" and "Senior Data Analyst" match.
_SYNONYMS = {"sr": "senior", "jr": "junior", "snr": "senior"}


def _title_key(title: str) -> str:
    """Title words in order-free form. Unlike ``tokens`` it KEEPS seniority words: a company
    hiring a "Data Analyst" and a "Senior Data Analyst" has two jobs, not one."""
    return " ".join(sorted({_SYNONYMS.get(w, w) for w in _WORD.findall(title.lower())}))


def fingerprint(p: Posting) -> tuple[str, str, str]:
    """Identity of an ad independent of its API id (the same ad is often re-posted)."""
    return (_title_key(p.title), p.company.lower().strip(), p.location.lower().strip())


def pay_fingerprint(p: Posting) -> tuple | None:
    """The same ad cross-posted under different company names (agency vs. brand name) keeps its
    exact stated salary. Same title words + location + exact stated pay range = one ad.
    Postings without a stated (non-estimated) range are never merged by this rule."""
    if p.salary_is_predicted or p.salary_min is None or p.salary_max is None:
        return None
    return (_title_key(p.title), p.location.lower().strip(), p.salary_min, p.salary_max)
