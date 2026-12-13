"""The market brief: output schemas and assembly.

Split of responsibilities:
* ``facts.py`` computes every number and confidence tag (Python, reproducible).
* The LLM returns ``BriefNarrative``: wording only (summary, insight phrasing, title choice).
  The outlook reason is not LLM text: it states the rule that fired, so it cannot contradict it.
* ``assemble_brief`` merges the two. Confidence, counts and evidence always come from the facts.
  Any LLM sentence containing a number that does not appear in the facts is replaced by the
  templated statement, so the brief cannot contain an invented figure.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field

from .facts import Confidence, MarketFacts, OutlookRating, OutlookSignals, fmt_money
from .models import QA, FetchRecord, HiringRequest, Posting, SearchPlan
from .skills import SOFT_SKILLS


# ============================================================ LLM output (wording only)
class InsightWording(BaseModel):
    fact_id: str = Field(description="The id of the fact this finding rewrites.")
    finding: str = Field(description="One or two sentences for a client. Numbers copied exactly from the fact.")


class BriefNarrative(BaseModel):
    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[InsightWording] = Field(description="One entry per fact id provided.")
    recommended_title: str = Field(description="Job title to advertise, chosen from the common titles given.")


# ============================================================ final brief
class Insight(BaseModel):
    id: str
    category: str
    finding: str
    confidence: Confidence
    confidence_reason: str
    postings: int  # number of postings behind the finding
    evidence_ids: list[str]  # the Adzuna ids of those postings


class ConvertedPay(BaseModel):
    """The band shown in the user's preferred currency: a display aid, not a market figure."""

    currency: str
    low: int
    high: int
    median: int
    rate: float  # 1 unit of the band's currency in ``currency``
    rate_date: str
    source: str


class SalaryBand(BaseModel):
    currency: str  # the currency the postings pay in; every figure is computed in it
    period: Literal["year"] = "year"
    low: int
    high: int
    median: int
    basis: str
    converted: Optional[ConvertedPay] = None  # set when the user prefers another currency


class Recommendations(BaseModel):
    job_title: str
    title_basis: str
    salary_band: Optional[SalaryBand]
    lead_skills: list[str]
    skills_basis: str


class HiringOutlook(BaseModel):
    rating: OutlookRating
    reason: str
    signals: OutlookSignals


class EvidencePosting(BaseModel):
    id: str
    title: str
    company: str
    location: str
    created: str
    salary_min: Optional[float]
    salary_max: Optional[float]
    salary_is_predicted: bool
    url: str


class RunNotes(BaseModel):
    request: str
    interpreted_as: Optional[HiringRequest]
    questions_asked: list[QA]
    assumptions: list[str]
    search_plan: Optional[SearchPlan]
    fetch_attempts: int
    api_calls: list[FetchRecord]
    postings_fetched: int
    postings_analysed: int
    relevant_postings: int
    data_quality: list[str]
    warnings: list[str]
    generated_at: str


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    evidence: list[EvidencePosting]  # every relevant posting the numbers are computed from


# ============================================================ traceability check
_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def _numbers(text: str) -> list[float]:
    out = []
    for m in _NUM.findall(text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def allowed_numbers(facts: MarketFacts) -> set[float]:
    sources = [f.statement for f in facts.facts] + [facts.outlook.reason, facts.role, facts.location,
                                                   facts.searched_where]
    sources += [t for t, _ in facts.common_titles]
    return {v for s in sources for v in _numbers(s)}


def untraceable(text: str, allowed: set[float]) -> list[float]:
    """Numbers in ``text`` that do not appear in the facts (small counts like 'top 3' are fine)."""
    bad = []
    for v in _numbers(text):
        if v <= 5 and v == int(v):
            continue
        if not any(abs(v - a) <= max(0.5, 0.005 * a) for a in allowed):
            bad.append(v)
    return bad


# Qualitative words the model may only use when the computed demand level supports them.
_SAYS_HIGH = re.compile(r"\b(?:high|strong|robust|booming|hot)\s+(?:hiring\s+)?demand\b|"
                        r"\bdemand\s+(?:is|remains)\s+(?:very\s+)?(?:high|strong|robust)\b|\bvery active\b", re.I)
_SAYS_LOW = re.compile(r"\b(?:low|weak|limited)\s+(?:hiring\s+)?demand\b|\bdemand\s+(?:is|remains)\s+(?:low|weak)\b|"
                       r"\bfew openings\b", re.I)


def contradicts_demand(text: str, facts: MarketFacts) -> bool:
    """True if ``text`` describes demand differently from the computed demand level."""
    level = facts.outlook.signals.demand_level
    if level in ("low", "medium") and _SAYS_HIGH.search(text):
        return True
    return level == "high" and bool(_SAYS_LOW.search(text))


# ============================================================ templates (also the LLM-free path)
def template_summary(f: MarketFacts) -> str:
    if not f.relevant:
        return (f"No relevant {f.role} postings were found for {f.location} in the last "
                f"{f.window_days} days, so this brief has no market figures. See the run notes.")
    parts = [f"{f.relevant} relevant {f.role} postings were found for "
             f"{f.searched_where or 'the whole country'} in the last {f.window_days} days."]
    if f.salary.median:
        parts.append(f"Median advertised pay is {fmt_money(f.salary.median, f.currency)} a year, "
                     f"based on {f.salary.used} postings that state a salary.")
    parts.append(f"The hiring outlook is {f.outlook.rating}.")
    return " ".join(parts)


def _round_band(v: float) -> int:
    step = 10_000 if v >= 200_000 else 1_000 if v >= 20_000 else 100
    return int(round(v / step) * step)


def assemble_brief(
    facts: MarketFacts,
    narrative: Optional[BriefNarrative],
    raw_request: str,
    request: Optional[HiringRequest],
    qa: list[QA],
    assumptions: list[str],
    plan: Optional[SearchPlan],
    fetch_attempts: int,
    fetch_log: list[FetchRecord],
    relevant_postings: list[Posting],
    warnings: list[str],
) -> MarketBrief:
    allowed = allowed_numbers(facts)
    warnings = list(warnings)
    wording = {w.fact_id: w.finding for w in (narrative.insights if narrative else [])}

    insights = []
    for fact in facts.facts:
        text = wording.get(fact.id, "").strip()
        bad = untraceable(text, allowed) if text else []
        if not text or bad or contradicts_demand(text, facts):
            if bad:
                warnings.append(f"Insight '{fact.id}': model wording had untraceable numbers {bad}; used the computed statement.")
            elif text:
                warnings.append(f"Insight '{fact.id}': model wording contradicted the computed demand level; used the computed statement.")
            text = fact.statement
        insights.append(Insight(id=fact.id, category=fact.category, finding=text, confidence=fact.confidence,
                                confidence_reason=fact.confidence_reason, postings=fact.evidence_count,
                                evidence_ids=fact.evidence_ids))

    summary = narrative.summary.strip() if narrative else ""
    if not summary or untraceable(summary, allowed) or summary.count(". ") > 3:
        if summary:
            warnings.append("Summary from the model failed the number check; used the computed summary.")
        summary = template_summary(facts)
    elif contradicts_demand(summary, facts):
        warnings.append(f"Summary from the model described demand differently from the computed level "
                        f"({facts.outlook.signals.demand_level}); used the computed summary.")
        summary = template_summary(facts)

    # Recommendations: title from what employers actually use; band and skills from the facts.
    common = [t for t, _ in facts.common_titles]
    chosen = narrative.recommended_title.strip() if narrative else ""
    if chosen.lower() not in {t.lower() for t in common} | {facts.role.lower()}:
        chosen = common[0] if common else facts.role
    title_basis = ("most common titles among relevant postings: "
                   + ", ".join(f"{t} ({c})" for t, c in facts.common_titles[:3])) if common else "the requested role"

    band = None
    s = facts.salary
    if s.used and s.p25 and s.p75 and s.median:
        conf = next((f.confidence for f in facts.facts if f.id == "salary"), "Low")
        basis = f"middle 50% of {s.used} postings with a stated salary (rounded)"
        if conf == "Low":
            basis += "; directional only, few postings state pay"
        band = SalaryBand(currency=s.currency, low=_round_band(s.p25), high=_round_band(s.p75),
                          median=_round_band(s.median), basis=basis)
    lead_skills = [k for k in facts.skills if k.name not in SOFT_SKILLS and k.postings > 0][:5]
    lead = [k.name for k in lead_skills]
    if lead_skills:
        where = "ad text" if lead_skills[0].method == "full_text_count" else "ad snippets"
        skills_basis = (f"share of {lead_skills[0].base} postings mentioning each in the {where}: "
                        + ", ".join(f"{k.name} {round(100 * k.share)}%" for k in lead_skills))
        if next((f.confidence for f in facts.facts if f.id == "skills_core"), "Low") == "Low":
            skills_basis += "; directional only"
    else:
        skills_basis = "no skills found"

    evidence = [EvidencePosting(id=p.id, title=p.title, company=p.company, location=p.location, created=p.created,
                                salary_min=p.salary_min, salary_max=p.salary_max,
                                salary_is_predicted=p.salary_is_predicted, url=p.url)
                for p in relevant_postings]

    return MarketBrief(
        role=facts.role,
        location=facts.location,
        summary=summary,
        insights=insights,
        recommendations=Recommendations(job_title=chosen, title_basis=title_basis, salary_band=band,
                                        lead_skills=lead, skills_basis=skills_basis),
        hiring_outlook=HiringOutlook(rating=facts.outlook.rating, reason=facts.outlook.reason, signals=facts.outlook.signals),
        run_notes=RunNotes(
            request=raw_request, interpreted_as=request, questions_asked=qa, assumptions=assumptions,
            search_plan=plan, fetch_attempts=fetch_attempts, api_calls=fetch_log,
            postings_fetched=facts.postings_fetched, postings_analysed=facts.postings_analysed,
            relevant_postings=facts.relevant, data_quality=facts.data_quality, warnings=warnings,
            generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        ),
        evidence=evidence,
    )


def add_conversion(brief: MarketBrief, rate) -> None:
    """Add the salary band in another currency (``rate`` is an ``fx.FxRate``)."""
    band = brief.recommendations.salary_band
    if band is None or rate is None or rate.base != band.currency:
        return
    band.converted = ConvertedPay(
        currency=rate.quote, low=_round_band(band.low * rate.rate), high=_round_band(band.high * rate.rate),
        median=_round_band(band.median * rate.rate), rate=rate.rate, rate_date=rate.date, source=rate.source,
    )


def facts_for_prompt(facts: MarketFacts) -> str:
    """Compact text given to the brief-writing LLM (no posting ids: they waste tokens)."""
    lines = [f"Role: {facts.role} | Location: {facts.location} | Searched: {facts.searched_where or 'whole country'}",
             "Facts (id [confidence]: statement):"]
    lines += [f"- {f.id} [{f.confidence}]: {f.statement}" for f in facts.facts]
    lines.append(f"Hiring outlook: {facts.outlook.rating}. Signals: {facts.outlook.reason}")
    if facts.common_titles:
        lines.append("Most common titles: " + ", ".join(f"{t} ({c})" for t, c in facts.common_titles))
    return "\n".join(lines)
