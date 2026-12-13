"""Batch analysis: the LLM reads postings for relevance, seniority and skills.

Postings are sent as compact lines with short references (p1, p2, ...) instead of ids and full
JSON, which keeps each batch at roughly 3k tokens. Anything the LLM skips or garbles is filled in
by deterministic fallbacks, so one bad batch never loses postings.
"""

from __future__ import annotations

import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage

from collections import Counter

from . import jobs_api, llm, prompts
from .config import settings
from .matching import is_exact_title, title_matches
from .models import AnalysedPosting, BatchAnalysis, BatchResult, FetchRecord, Posting, SearchPlan, SkillCheck
from .skills import SOFT_SKILLS, UNMEASURABLE, extract_skills, normalize_skill, normalize_skills

log = logging.getLogger(__name__)

SNIPPET_CHARS = 300  # enough for relevance and seniority; skill shares come from full-text counts


def select_for_analysis(postings: list[Posting], variants: list[str]) -> tuple[list[Posting], int]:
    """Title matches first, then newest; capped at ``max_analysed``. Returns (chosen, left out)."""
    ranked = sorted(postings, key=lambda p: (title_matches(p.title, variants), p.created), reverse=True)
    chosen = ranked[: settings.max_analysed]
    return chosen, len(postings) - len(chosen)


def make_batches(postings: list[Posting]) -> list[list[Posting]]:
    size = max(1, settings.batch_size)
    return [postings[i : i + size] for i in range(0, len(postings), size)]


def _line(ref: str, p: Posting) -> str:
    snippet = " ".join(p.description.split())[:SNIPPET_CHARS]
    return f"{ref} | {p.title} | {p.company} | {snippet}"


_SENIORITY_RULES = [
    ("intern", ("intern", "trainee", "apprentice", "student")),
    ("lead", ("lead", "head", "principal", "manager", "director", "architect", "vp")),
    ("senior", ("senior", "sr", "staff", "expert")),
    ("entry", ("entry", "junior", "jr", "graduate", "fresher", "associate")),
    ("mid", ("mid", "intermediate", "ii")),
]


def normalize_seniority(raw: str) -> str:
    """Map whatever the model wrote to one of the six tags (unrecognised -> 'unknown')."""
    words = set(re.findall(r"[a-z]+", (raw or "").lower()))
    for tag, keys in _SENIORITY_RULES:
        if words & set(keys):
            return tag
    return "unknown"


def fallback_analysis(p: Posting, variants: list[str]) -> AnalysedPosting:
    """No LLM: relevance from the title, skills from the known-skills dictionary."""
    return AnalysedPosting(
        id=p.id,
        relevant=title_matches(p.title, variants),
        skills=extract_skills(f"{p.title} {p.description}"),
        method="fallback",
    )


def analyse_batch(batch_id: int, postings: list[Posting], role: str, location: str,
                  variants: list[str], model: str | None) -> BatchResult:
    refs = {f"p{i + 1}": p for i, p in enumerate(postings)}
    body = "\n".join(_line(ref, p) for ref, p in refs.items())
    messages = [
        SystemMessage(prompts.ANALYSE_SYSTEM),
        HumanMessage(f"Target role: {role}\nLocation: {location}\n"
                     f"Postings (ref | title | company | text):\n{body}"),
    ]

    error = None
    by_ref = {}
    try:
        # Fall back to the other batch models first, keeping the primary model free for the brief.
        others = [m for m in settings.batch_models if m != model]
        result = llm.structured(BatchAnalysis, messages, max_tokens=60 * len(postings) + 300, model=model,
                                fallbacks=others)
        by_ref = {a.ref.strip(): a for a in result.postings}
    except llm.LLMError as exc:
        error = str(exc)[:300]
        log.warning("Batch %d fell back to rules: %s", batch_id, error)

    analysed, fallbacks, overridden = [], 0, 0
    for ref, p in refs.items():
        a = by_ref.get(ref)
        if a is None:
            analysed.append(fallback_analysis(p, variants))
            fallbacks += 1
            continue
        relevant = a.relevant
        if not relevant and is_exact_title(p.title, variants):
            # Safety net: the title IS the role. The model only sees a truncated snippet; the
            # employer's own title is stronger evidence. Counted and reported in data quality.
            relevant, overridden = True, overridden + 1
        analysed.append(AnalysedPosting(id=p.id, relevant=relevant, seniority=normalize_seniority(a.seniority),
                                        skills=normalize_skills(a.skills)))
    return BatchResult(batch_id=batch_id, model=model if not error else None,
                       postings=analysed, fallback_count=fallbacks, overridden=overridden, error=error)


# ----------------------------------------------------------------------------- skill measurement
def skill_candidates(plan: SearchPlan, postings: list[Posting], limit: int) -> list[tuple[str, str]]:
    """Skills worth measuring: the planner's hypotheses, then the known skills most often seen in
    the snippets of title-matching postings (dictionary scan, no LLM, so this can run in parallel
    with the LLM batches)."""
    matching = [p for p in postings if title_matches(p.title, plan.title_variants)]
    from_snippets = Counter(s for p in matching for s in extract_skills(f"{p.title} {p.description}"))
    out: dict[str, str] = {}
    skip = SOFT_SKILLS | UNMEASURABLE
    for raw in plan.expected_skills:
        name = normalize_skill(raw)
        if name and name not in skip:
            out.setdefault(name, "plan")
    for name, _ in from_snippets.most_common():
        if name not in skip and len(name) > 1:
            out.setdefault(name, "snippets")
    # Keep room for snippet skills so the measurement is not only the model's prior.
    plan_part = [(n, s) for n, s in out.items() if s == "plan"][: max(1, limit - 3)]
    snippet_part = [(n, s) for n, s in out.items() if s == "snippets"]
    return (plan_part + snippet_part)[:limit]


def measurement_base(plan: SearchPlan, fetch_log: list[FetchRecord]) -> tuple[str, int] | None:
    """The title search to measure within, and how many ads it has (from a fetch already made)."""
    usable = [r for r in fetch_log if not r.error and r.title_only and r.page == 1 and r.total_available
              and r.where == plan.where and r.max_days_old == plan.max_days_old]
    if not usable:
        return None
    main = next((r for r in usable if r.what.lower() == plan.title_variants[0].lower()), None)
    best = main or max(usable, key=lambda r: r.total_available)
    return best.what, best.total_available


def measure_skills(plan: SearchPlan, postings: list[Posting], fetch_log: list[FetchRecord]) -> tuple[list[SkillCheck], list[str]]:
    """Count each candidate skill in the full text of real ads. Returns (checks, notes)."""
    base = measurement_base(plan, fetch_log)
    if base is None:
        return [], ["Skill shares could not be measured (no successful title search to measure within)."]
    title, base_count = base
    checks, notes = [], []
    for skill, source in skill_candidates(plan, postings, settings.skill_checks_per_run):
        check = SkillCheck(skill=skill, title=title, base=base_count, source=source)
        try:
            res = jobs_api.count_skill_mentions(title, skill, plan.where, plan.country_code, plan.max_days_old)
            check.mentions = min(res.total, base_count)
            check.sample_ids, check.from_cache = res.sample_ids, res.from_cache
        except jobs_api.JobsAPIError as exc:
            check.error = f"{exc.kind}: {exc}"
            checks.append(check)
            if exc.kind in ("budget", "rate_limited", "auth", "config", "offline"):
                notes.append(f"Stopped measuring skills early: {exc}")
                break
            continue
        checks.append(check)
    return checks, notes
