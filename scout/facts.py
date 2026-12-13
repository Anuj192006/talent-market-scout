"""Turns analysed postings into facts: every number, confidence tag and the outlook.

The LLM never computes anything here. Each ``Fact`` carries a statement with exact numbers,
a confidence tag decided by the documented thresholds below, and the ids of the postings it
is based on, so every figure in the brief can be traced back to real ads.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel

from .models import ADZUNA_COUNTRIES, AnalysedPosting, BatchResult, FetchRecord, HiringRequest, Posting, SearchPlan, SkillCheck
from .analysis import measurement_base
from .salary import SalaryStats, salary_stats
from .skills import SOFT_SKILLS

Confidence = Literal["High", "Medium", "Low"]
OutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]

# ---------------------------------------------------------------- confidence thresholds
# Volume-type facts (demand, recency, employers, seniority): how many relevant postings back them.
VOLUME_HIGH, VOLUME_MEDIUM = 50, 20
# Salary: postings with a real (not estimated) salary behind the median, and how consistent
# they are (IQR / median). A wide spread means the "typical" figure is less reliable.
SALARY_HIGH, SALARY_MEDIUM, SALARY_MAX_SPREAD = 20, 8, 0.8
# Skills: postings that mention the skill (top three must all clear the bar).
SKILL_HIGH, SKILL_HIGH_SHARE, SKILL_MEDIUM = 15, 0.25, 6

# ---------------------------------------------------------------- outlook thresholds
# Demand per week = matching ads listed by the API x share judged relevant / weeks in window.
DEMAND_HIGH_PER_WEEK, DEMAND_MEDIUM_PER_WEEK = 50, 10
SPREAD_MANY_EMPLOYERS = 0.5  # distinct employers / relevant postings
SENIOR_HEAVY = 0.5  # share of ALL relevant postings that explicitly ask for senior or lead level


class Fact(BaseModel):
    id: str
    category: Literal["demand", "compensation", "skills", "employers", "seniority"]
    statement: str
    confidence: Confidence
    confidence_reason: str
    evidence_count: int
    evidence_ids: list[str]


class SkillCount(BaseModel):
    name: str
    postings: int  # postings mentioning the skill
    share: float  # postings / base
    base: int  # postings the share is out of
    method: Literal["full_text_count", "snippets"]
    evidence_ids: list[str]


class Recency(BaseModel):
    last_7_days: int = 0
    last_14_days: int = 0
    last_30_days: int = 0
    median_age_days: Optional[float] = None
    undated: int = 0


class OutlookSignals(BaseModel):
    weekly_new_postings: Optional[float]
    demand_level: Literal["high", "medium", "low", "unknown"]
    distinct_employers: int
    employer_spread: Optional[float]
    senior_share: Optional[float]
    # How weekly_new_postings was estimated (shown in the outlook reason).
    market_size: Optional[int] = None  # ads with the main title in the window (Adzuna's count)
    relevant_share: Optional[float] = None  # share of the analysed sample judged relevant
    window_days: int = 30


class Outlook(BaseModel):
    rating: OutlookRating
    reason: str
    signals: OutlookSignals


class MarketFacts(BaseModel):
    role: str
    location: str
    searched_where: str
    country_code: Optional[str]
    currency: str
    window_days: int
    postings_fetched: int
    postings_analysed: int
    not_analysed: int
    relevant: int
    irrelevant: int
    market_size_reported: Optional[int]
    recency: Recency
    top_employers: list[tuple[str, int]]
    distinct_employers: int
    salary: SalaryStats
    skills: list[SkillCount]
    seniority_mix: dict[str, int]
    common_titles: list[tuple[str, int]]
    outlook: Outlook
    facts: list[Fact]
    data_quality: list[str]
    location_widened: bool
    fallback_postings: int


# ---------------------------------------------------------------- formatting
def fmt_int(n: float) -> str:
    return f"{round(n):,}"


def fmt_pct(x: float) -> str:
    return f"{round(100 * x)}%"


def fmt_money(v: float, currency: str) -> str:
    text = f"{currency} {round(v):,}"
    if currency == "INR" and v >= 100_000:
        text += f" ({v / 100_000:.1f} lakh)"
    return text


def _level(n: int, high: int, medium: int) -> Confidence:
    return "High" if n >= high else "Medium" if n >= medium else "Low"


def _cap(conf: Confidence, cap: Confidence) -> Confidence:
    order = ["Low", "Medium", "High"]
    return order[min(order.index(conf), order.index(cap))]


def _age_days(created: str, now: datetime) -> Optional[float]:
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except ValueError:
        return None
    return max(0.0, (now - dt).total_seconds() / 86400)


_COMPANY_SUFFIX = re.compile(
    r"[,.]?\s+(inc|incorporated|corp|corporation|co|company|ltd|limited|llc|llp|plc|gmbh|ag|sa|"
    r"pvt|private|pte|technologies|technology|group|holdings)\.?$", re.I)


def employer_key(name: str) -> str:
    """'Oracle Corporation', 'Oracle Inc.' and 'ORACLE' count as one employer."""
    key = name.strip()
    while True:
        shorter = _COMPANY_SUFFIX.sub("", key).strip()
        if shorter == key or not shorter:
            return key.lower()
        key = shorter


_TITLE_NOISE = re.compile(r"\s*[\(\[|].*$|\s+[-–—/,:].*$")


def _clean_title(title: str) -> str:
    return _TITLE_NOISE.sub("", title).strip().title()


# ---------------------------------------------------------------- main
def build_facts(
    request: HiringRequest,
    plan: Optional[SearchPlan],
    postings: list[Posting],
    batches: list[BatchResult],
    fetch_log: list[FetchRecord],
    not_analysed: int,
    skill_checks: Optional[list[SkillCheck]] = None,
    now: Optional[datetime] = None,
) -> MarketFacts:
    now = now or datetime.now(timezone.utc)
    # Salaries are always computed in the currency the postings are paid in; the user's display
    # currency (request.currency) is applied later as a labelled conversion of the band.
    currency = ADZUNA_COUNTRIES.get(request.country_code or "", ("", request.currency or "USD"))[1]
    window = plan.max_days_old if plan else 30
    searched_where = plan.where if plan else request.location
    by_id = {p.id: p for p in postings}

    analyses: list[AnalysedPosting] = [a for b in batches for a in b.postings if a.id in by_id]
    relevant_a = [a for a in analyses if a.relevant]
    relevant = [by_id[a.id] for a in relevant_a]
    ids = [p.id for p in relevant]
    n = len(relevant)
    fallback_postings = sum(b.fallback_count for b in batches)

    widened = (not searched_where.strip()) or (request.location.lower() not in searched_where.lower()
                                               and searched_where.lower() not in request.location.lower())
    quality: list[str] = []
    if widened:
        quality.append(f"The search was widened from '{request.location}' to "
                       f"'{searched_where or 'the whole country'}' to find enough postings.")
    if fallback_postings:
        quality.append(f"{fallback_postings} postings were analysed by rules because the language "
                       "model skipped them or was unavailable.")
    overridden = sum(b.overridden for b in batches)
    if overridden:
        quality.append(f"{overridden} postings titled exactly as the role were kept as relevant although "
                       "the language model judged them off-role from their snippet.")
    if not_analysed:
        quality.append(f"{not_analysed} lower-priority postings were fetched but not analysed (cap).")

    # ---- demand & recency
    # One market-size number for the whole brief: the main title search, also the base for skills.
    base = measurement_base(plan, fetch_log) if plan else None
    market_size = base[1] if base else None

    ages = [a for a in (_age_days(p.created, now) for p in relevant) if a is not None]
    rec = Recency(
        last_7_days=sum(a <= 7 for a in ages),
        last_14_days=sum(a <= 14 for a in ages),
        last_30_days=sum(a <= 30 for a in ages),
        median_age_days=round(sorted(ages)[len(ages) // 2], 1) if ages else None,
        undated=n - len(ages),
    )

    # ---- employers, titles, seniority
    # Count by normalised name; display the most common spelling of each employer.
    known_companies = [p.company for p in relevant if p.company and p.company != "Unknown"]
    employers = Counter(employer_key(c) for c in known_companies)
    spelling: dict[str, Counter] = {}
    for c in known_companies:
        spelling.setdefault(employer_key(c), Counter())[c] += 1
    top_employers = [(spelling[k].most_common(1)[0][0], count) for k, count in employers.most_common(5)]
    titles = Counter(_clean_title(p.title) for p in relevant).most_common(5)
    seniority = Counter(a.seniority for a in relevant_a)

    # ---- salary
    sal = salary_stats(relevant, currency)

    # ---- skills: full-text counts when measured, else counted in snippets (once per posting)
    measured = [c for c in (skill_checks or []) if c.mentions is not None and c.base]
    if measured:
        skills = [SkillCount(name=c.skill, postings=c.mentions, share=round(c.mentions / c.base, 3), base=c.base,
                             method="full_text_count", evidence_ids=c.sample_ids) for c in measured]
        quality.append(f"Skill shares are Adzuna full-text counts within the {measured[0].base} ads titled "
                       f"'{measured[0].title}'. Only candidate skills were measured (proposed by the planner or "
                       "seen in snippets), so a common skill nobody proposed could be missing.")
    else:
        skill_ids: dict[str, list[str]] = {}
        for a in relevant_a:
            for s in a.skills:
                skill_ids.setdefault(s, []).append(a.id)
        skills = [SkillCount(name=s, postings=len(v), share=round(len(v) / n, 3), base=n, method="snippets",
                             evidence_ids=v) for s, v in skill_ids.items()]
        quality.append("Skills were counted in ad snippets (Adzuna returns only ~500 characters per ad), "
                       "so they are a lower bound: requirements later in an ad are missed.")
    skills.sort(key=lambda s: (-s.postings, s.name))

    # ---- outlook
    precision = (n / len(analyses)) if analyses else 0
    weekly = (market_size * precision / (window / 7)) if market_size is not None and analyses else None
    demand_level = ("unknown" if weekly is None else "high" if weekly >= DEMAND_HIGH_PER_WEEK
                    else "medium" if weekly >= DEMAND_MEDIUM_PER_WEEK else "low")
    # Over all relevant postings: an unstated level is not evidence of seniority.
    senior_share = ((seniority["senior"] + seniority["lead"]) / n) if n else None
    spread = (len(employers) / n) if n else None
    signals = OutlookSignals(weekly_new_postings=round(weekly, 1) if weekly is not None else None,
                             demand_level=demand_level, distinct_employers=len(employers),
                             employer_spread=round(spread, 2) if spread is not None else None,
                             senior_share=round(senior_share, 2) if senior_share is not None else None,
                             market_size=market_size, relevant_share=round(precision, 2) if analyses else None,
                             window_days=window)
    outlook = decide_outlook(signals)

    facts = _facts(request, n, len(postings), len(analyses), window, searched_where, market_size, rec,
                   top_employers, len(employers), sal, skills, seniority, widened, fallback_postings, ids,
                   [a.id for a in relevant_a if a.seniority != "unknown"])

    return MarketFacts(
        role=request.role, location=request.location, searched_where=searched_where,
        country_code=request.country_code, currency=currency, window_days=window,
        postings_fetched=len(postings), postings_analysed=len(analyses), not_analysed=not_analysed,
        relevant=n, irrelevant=len(analyses) - n, market_size_reported=market_size, recency=rec,
        top_employers=top_employers, distinct_employers=len(employers), salary=sal, skills=skills[:15],
        seniority_mix=dict(seniority), common_titles=titles, outlook=outlook, facts=facts,
        data_quality=quality, location_widened=widened, fallback_postings=fallback_postings,
    )


def _per_week(x: float) -> str:
    return f"{x:.1f}" if x < 20 else fmt_int(x)


def decide_outlook(s: OutlookSignals) -> Outlook:
    """Rule-based outlook from demand-side signals (the API has no data on candidate supply).

    The reason names the rule that fired and its numbers, so it always agrees with the label.
    """
    weekly = s.weekly_new_postings
    senior = s.senior_share or 0
    spread = s.employer_spread or 0
    if weekly is None:
        demand = "unknown demand"
    else:
        how = (f"; {fmt_int(s.market_size)} ads with the title in {s.window_days} days x {fmt_pct(s.relevant_share)} "
               f"judged relevant") if s.market_size is not None and s.relevant_share is not None else ""
        demand = (f"about {_per_week(weekly)} relevant ads a week on Adzuna ({s.demand_level} demand: high >= "
                  f"{DEMAND_HIGH_PER_WEEK}, medium >= {DEMAND_MEDIUM_PER_WEEK}{how})")

    if s.demand_level == "high" and senior >= SENIOR_HEAVY:
        rating, why = "Hard to fill", f"{demand} and {fmt_pct(senior)} of postings ask for senior or lead experience"
    elif s.demand_level == "medium" and senior >= SENIOR_HEAVY + 0.1:
        rating, why = "Hard to fill", f"{demand}, with {fmt_pct(senior)} of postings asking for senior or lead experience"
    elif s.demand_level in ("high", "medium") and spread >= SPREAD_MANY_EMPLOYERS:
        rating, why = "Competitive", f"{demand} spread across {s.distinct_employers} different employers"
    elif s.demand_level == "high":
        rating, why = "Competitive", f"{demand}"
    elif s.demand_level == "unknown":
        rating, why = "Favourable", "too little data to show competition; treat as directional"
    else:
        rating, why = "Favourable", f"{demand}: relatively few openings, so standard pay should compete"
    return Outlook(rating=rating, reason=why[0].upper() + why[1:] + ".", signals=s)


def _facts(request, n, fetched, analysed, window, where, market_size, rec: Recency, top_employers,
           distinct, sal: SalaryStats, skills: list[SkillCount], seniority: Counter, widened: bool,
           fallback_postings: int, ids: list[str], seniority_ids: list[str]) -> list[Fact]:
    facts: list[Fact] = []
    place = where or "the whole country"
    vol_conf = _level(n, VOLUME_HIGH, VOLUME_MEDIUM)
    vol_reason = f"{n} relevant postings (High >= {VOLUME_HIGH}, Medium >= {VOLUME_MEDIUM})"
    if widened and vol_conf == "High":
        vol_conf, vol_reason = "Medium", vol_reason + "; capped at Medium because the location was widened"

    demand = (f"{fmt_int(n)} relevant {request.role} postings in {place} from the last {window} days "
              f"({fmt_int(analysed - n)} of {fmt_int(analysed)} analysed postings were other roles).")
    if market_size is not None:
        demand += f" Adzuna lists {fmt_int(market_size)} ads with the main title in that window."
    facts.append(Fact(id="demand", category="demand", statement=demand, confidence=vol_conf,
                      confidence_reason=vol_reason, evidence_count=n, evidence_ids=ids))

    if n:
        dated = n - rec.undated
        recency = (f"{fmt_int(rec.last_7_days)} of {fmt_int(dated)} dated postings "
                   f"({fmt_pct(rec.last_7_days / dated) if dated else '0%'}) were posted in the last 7 days")
        if rec.median_age_days is not None:
            recency += f"; the median posting is {rec.median_age_days:g} days old"
        facts.append(Fact(id="recency", category="demand", statement=recency + ".", confidence=vol_conf,
                          confidence_reason=vol_reason, evidence_count=dated, evidence_ids=ids))

    if top_employers:
        listed = ", ".join(f"{name} ({c})" for name, c in top_employers)
        top_share = sum(c for _, c in top_employers) / n
        statement = (f"{distinct} different employers are hiring; the most active are {listed}. "
                     f"The top {len(top_employers)} account for {fmt_pct(top_share)} of postings.")
        facts.append(Fact(id="employers", category="employers", statement=statement, confidence=vol_conf,
                          confidence_reason=vol_reason, evidence_count=n, evidence_ids=ids))

    # Compensation
    if sal.used:
        spread = (sal.p75 - sal.p25) / sal.median if sal.median else 1
        conf = _level(sal.used, SALARY_HIGH, SALARY_MEDIUM)
        reason = f"{sal.used} postings with a stated salary (High >= {SALARY_HIGH}, Medium >= {SALARY_MEDIUM})"
        if conf == "High" and spread > SALARY_MAX_SPREAD:
            conf, reason = "Medium", reason + f"; capped at Medium: wide spread (IQR is {fmt_pct(spread)} of the median)"
        if widened and conf == "High":
            conf, reason = "Medium", reason + "; capped at Medium because the location was widened"
        statement = (f"Median advertised pay is {fmt_money(sal.median, sal.currency)} a year; the middle 50% "
                     f"of postings pay {fmt_money(sal.p25, sal.currency)} to {fmt_money(sal.p75, sal.currency)} "
                     f"(based on {sal.used} postings that state a salary).")
        if sal.annualised_from_other_periods:
            statement += f" {sal.annualised_from_other_periods} hourly, daily or monthly figures were converted to annual."
        facts.append(Fact(id="salary", category="compensation", statement=statement, confidence=conf,
                          confidence_reason=reason, evidence_count=sal.used, evidence_ids=sal.evidence_ids))
    if n:
        statement = (f"{fmt_pct(sal.share_disclosed)} of relevant postings ({sal.disclosed} of "
                     f"{sal.postings_considered}) state a salary.")
        if sal.excluded_estimates:
            statement += f" {sal.excluded_estimates} salaries estimated by Adzuna were excluded."
        facts.append(Fact(id="pay_disclosure", category="compensation", statement=statement,
                          confidence=_level(n, VOLUME_HIGH, VOLUME_MEDIUM), confidence_reason=vol_reason,
                          evidence_count=n, evidence_ids=ids))

    # Skills
    hard = [s for s in skills if s.name not in SOFT_SKILLS and s.postings > 0]
    core, secondary = hard[:3], hard[3:8]
    def skill_conf(group: list[SkillCount]) -> tuple[Confidence, str]:
        """Judged on the weakest skill in the group: every listed skill must clear the bar."""
        weakest = min(group, key=lambda k: k.postings)
        conf = ("High" if weakest.postings >= SKILL_HIGH and weakest.share >= SKILL_HIGH_SHARE
                else "Medium" if weakest.postings >= SKILL_MEDIUM else "Low")
        return conf, (f"the least-mentioned listed skill appears in {weakest.postings} postings, "
                      f"{fmt_pct(weakest.share)} (High >= {SKILL_HIGH} and >= {fmt_pct(SKILL_HIGH_SHARE)}, "
                      f"Medium >= {SKILL_MEDIUM})")

    if core:
        conf, reason = skill_conf(core)
        if core[0].method == "snippets" and fallback_postings > 0.2 * max(n, 1) and conf == "High":
            conf, reason = "Medium", reason + "; capped at Medium: many postings analysed by rules"
        if widened and conf == "High":
            conf, reason = "Medium", reason + "; capped at Medium because the location was widened"
        listed = ", ".join(f"{s.name} in {s.postings} ({fmt_pct(s.share)})" for s in core)
        if core[0].method == "full_text_count":
            lead = f"Of {core[0].base} ads with this title in {place}, the most requested skills are "
            suffix = " (counted in the full ad text)."
        else:
            lead = f"Of {core[0].base} relevant postings, the most requested skills are "
            suffix = " (counted in ad snippets only, so a lower bound)."
        core_ids = sorted({i for s in core for i in s.evidence_ids})
        facts.append(Fact(id="skills_core", category="skills", statement=lead + listed + suffix, confidence=conf,
                          confidence_reason=reason, evidence_count=max(s.postings for s in core),
                          evidence_ids=core_ids))
    if secondary:
        listed = ", ".join(f"{s.name} in {s.postings} ({fmt_pct(s.share)})" for s in secondary)
        sec_ids = sorted({i for s in secondary for i in s.evidence_ids})
        conf, reason = skill_conf(secondary)
        if widened and conf == "High":
            conf, reason = "Medium", reason + "; capped at Medium because the location was widened"
        facts.append(Fact(id="skills_secondary", category="skills",
                          statement=f"Also requested: {listed} of the same {secondary[0].base} postings.",
                          confidence=conf, confidence_reason=reason,
                          evidence_count=max(s.postings for s in secondary), evidence_ids=sec_ids))

    known = {k: v for k, v in seniority.items() if k != "unknown"}
    if known:
        total = sum(known.values())
        mix = ", ".join(f"{k} {fmt_pct(v / total)}" for k, v in sorted(known.items(), key=lambda kv: -kv[1]))
        statement = f"Seniority where stated ({total} postings): {mix}."
        if seniority.get("unknown"):
            statement += f" {seniority['unknown']} postings do not state a level."
        facts.append(Fact(id="seniority", category="seniority", statement=statement,
                          confidence=_level(total, VOLUME_HIGH, VOLUME_MEDIUM),
                          confidence_reason=f"{total} postings state a level",
                          evidence_count=total, evidence_ids=seniority_ids))
    return facts
