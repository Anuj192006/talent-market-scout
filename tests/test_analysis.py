"""Salary normalisation, skill merging, confidence/outlook rules and the number check."""

from datetime import datetime, timezone

from scout.brief import BriefNarrative, InsightWording, assemble_brief, untraceable, allowed_numbers
from scout.facts import OutlookSignals, build_facts, decide_outlook
from scout.models import AnalysedPosting, BatchResult, FetchRecord, HiringRequest, Posting, SearchPlan
from scout.salary import detect_period, salary_stats
from scout.skills import extract_skills, normalize_skills

NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


def post(i, title="Data Analyst", lo=None, hi=None, predicted=False, desc="", company=None, days=3):
    return Posting(id=str(i), title=title, company=company or f"Co{i % 7}", description=desc,
                   salary_min=lo, salary_max=hi, salary_is_predicted=predicted,
                   created=f"2026-12-{12 - days:02d}T00:00:00Z")


# ---------------------------------------------------------------- salary
def test_predicted_salaries_are_excluded_and_counted():
    ps = [post(1, lo=800_000, hi=1_000_000), post(2, lo=900_000, predicted=True), post(3)]
    s = salary_stats(ps, "INR")
    assert s.disclosed == 1 and s.excluded_estimates == 1
    assert s.share_disclosed == round(1 / 3, 3)
    assert s.median == 900_000


def test_period_from_text_beats_magnitude():
    p = post(1, lo=40_000, hi=50_000, desc="Salary Rs 40,000 - 50,000 per month")
    assert detect_period(p, 45_000, "INR")[0] == "month"
    # "monthly" not attached to a number is ignored -> magnitude decides (annual)
    q = post(2, lo=800_000, desc="You will own monthly reporting for leadership")
    assert detect_period(q, 800_000, "INR")[0] == "year"


def test_hourly_values_are_annualised():
    s = salary_stats([post(1, lo=50, hi=70)], "USD")
    assert s.median == 60 * 2080 and s.annualised_from_other_periods == 1


def test_outliers_do_not_move_the_median():
    ps = [post(i, lo=v) for i, v in enumerate([90_000, 95_000, 100_000, 105_000, 110_000, 900_000])]
    s = salary_stats(ps, "USD")
    assert s.excluded_outliers == 1 and s.median == 100_000


# ---------------------------------------------------------------- skills
def test_spelling_variants_merge_and_count_once_per_posting():
    assert normalize_skills(["Postgres", "postgresql", "PostgreSQL", "powerbi", "Power BI"]) == ["PostgreSQL", "Power BI"]


def test_fallback_extractor_avoids_common_words():
    found = extract_skills("Build REST services in node with SQL; go to the office")
    assert "SQL" in found and "Go" not in found and "Node.js" not in found


# ---------------------------------------------------------------- facts, confidence, outlook
def build(n, salaried=0, skills=("SQL",)):
    ps = [post(i, lo=1_000_000 + 10_000 * i if i < salaried else None) for i in range(n)]
    batch = BatchResult(batch_id=0, postings=[AnalysedPosting(id=p.id, relevant=True, seniority="mid",
                                                              skills=list(skills)) for p in ps])
    log = [FetchRecord(attempt=0, what="Data Analyst", where="Bangalore", country_code="in",
                       max_days_old=30, page=1, total_available=400)]
    req = HiringRequest(role="Data Analyst", location="Bangalore", country_code="in", currency="INR")
    plan = SearchPlan(title_variants=["Data Analyst"], where="Bangalore", country_code="in")
    return build_facts(req, plan, ps, [batch], log, 0, now=NOW)


def test_confidence_follows_documented_thresholds():
    many = {f.id: f.confidence for f in build(60, salaried=25).facts}
    few = {f.id: f.confidence for f in build(10, salaried=3).facts}
    assert many["demand"] == "High" and many["salary"] == "High" and many["skills_core"] == "High"
    assert few["demand"] == "Low" and few["salary"] == "Low"


def test_every_fact_has_evidence_ids_matching_its_count():
    for f in build(30, salaried=10).facts:
        assert len(f.evidence_ids) == f.evidence_count or f.id == "employers"


def test_outlook_rules():
    sig = dict(distinct_employers=40, weekly_new_postings=80.0, demand_level="high")
    assert decide_outlook(OutlookSignals(**sig, employer_spread=0.7, senior_share=0.6)).rating == "Hard to fill"
    assert decide_outlook(OutlookSignals(**sig, employer_spread=0.7, senior_share=0.2)).rating == "Competitive"
    low = dict(sig, demand_level="low", weekly_new_postings=3.0)
    assert decide_outlook(OutlookSignals(**low, employer_spread=0.9, senior_share=0.2)).rating == "Favourable"


# ---------------------------------------------------------------- number check
def test_invented_numbers_are_replaced_by_computed_statement():
    facts = build(60, salaried=25)
    allowed = allowed_numbers(facts)
    assert untraceable("60 relevant postings", allowed) == []
    assert untraceable("about 75,000 postings", allowed) == [75000.0]

    narrative = BriefNarrative(
        summary="A strong market with 999 openings.",  # invented number
        insights=[InsightWording(fact_id="demand", finding="There are 12,345 jobs.")],
        recommended_title="Chief Wizard",  # not an observed title
        outlook_reason="Because.",
    )
    req = HiringRequest(role="Data Analyst", location="Bangalore", country_code="in", currency="INR")
    brief = assemble_brief(facts, narrative, "Data Analyst, Bangalore", req, [], [], None, 1, [], [], [])
    demand = next(i for i in brief.insights if i.id == "demand")
    assert "12,345" not in demand.finding and demand.finding == facts.facts[0].statement
    assert "999" not in brief.summary
    assert brief.recommendations.job_title == "Data Analyst"
    assert any("untraceable" in w for w in brief.run_notes.warnings)


def test_wording_that_contradicts_the_demand_level_is_replaced():
    from scout.brief import contradicts_demand

    facts = build(60, salaried=25)
    facts.outlook.signals.demand_level = "low"
    assert contradicts_demand("Demand is high for this role.", facts)
    assert contradicts_demand("A very active market with strong demand for SQL.", facts)
    assert not contradicts_demand("Openings are relatively few.", facts)

    narrative = BriefNarrative(summary="Demand is high in Bangalore.", insights=[], recommended_title="Data Analyst")
    req = HiringRequest(role="Data Analyst", location="Bangalore", country_code="in", currency="INR")
    brief = assemble_brief(facts, narrative, "Data Analyst, Bangalore", req, [], [], None, 1, [], [], [])
    assert "Demand is high" not in brief.summary
    assert any("described demand differently" in w for w in brief.run_notes.warnings)

    facts.outlook.signals.demand_level = "high"
    assert contradicts_demand("There are few openings.", facts)
    assert not contradicts_demand("Demand is high.", facts)


def test_unrelated_period_words_are_ignored():
    # "9 hours a day" must not turn an annual 1.6M into a daily rate
    p = post(1, lo=1_200_000, hi=2_000_000, desc="Work 9 hours a day in a hybrid setup")
    assert detect_period(p, 1_600_000, "INR")[0] == "year"


def test_lakh_units_are_understood():
    p = post(1, lo=1_200_000, hi=1_200_000, desc="CTC up to 12 LPA")
    assert detect_period(p, 1_200_000, "INR") == ("year", "text")


def test_implausible_values_are_excluded():
    s = salary_stats([post(1, lo=90_000), post(2, lo=3)], "USD")  # "3" has no plausible reading
    assert s.used == 1 and s.excluded_implausible == 1


def test_employer_spellings_are_merged():
    from scout.facts import employer_key
    assert employer_key("Oracle Corporation") == employer_key("Oracle") == employer_key("ORACLE Inc.")
    assert employer_key("Tata Consultancy Services Pvt Ltd") == "tata consultancy services"


def test_free_text_seniority_is_normalised():
    from scout.analysis import normalize_seniority
    assert normalize_seniority("director") == "lead"
    assert normalize_seniority("Sr. engineer") == "senior"
    assert normalize_seniority("part-time student") == "intern"
    assert normalize_seniority("net/fullstack engineer") == "unknown"


def test_generic_terms_are_never_measured():
    from scout.analysis import skill_candidates
    plan = SearchPlan(title_variants=["Software Engineer"], where="Austin", country_code="us",
                      expected_skills=["Python", "Testing", "AI", "Java", "R"])
    names = [n for n, _ in skill_candidates(plan, [], limit=8)]
    assert names == ["Python", "Java"]


def test_cross_posted_ad_with_identical_pay_is_one_posting():
    from scout.matching import pay_fingerprint
    from scout.models import Posting

    a = Posting(id="1", title="Data Engineer", company="TXP", location="London",
                salary_min=111280, salary_max=111540)
    b = a.model_copy(update={"id": "2", "company": "TXP Technology x People"})
    c = a.model_copy(update={"id": "3", "salary_is_predicted": True})  # estimates never merge
    assert pay_fingerprint(a) == pay_fingerprint(b)
    assert pay_fingerprint(c) is None


def test_llm_cannot_reject_a_posting_titled_exactly_as_the_role(monkeypatch):
    from scout import analysis, llm
    from scout.matching import is_exact_title
    from scout.models import BatchAnalysis, Posting, PostingAnalysis

    assert is_exact_title("Sr. Data Analyst", ["Data Analyst"])
    assert is_exact_title("Data Analyst II", ["Data Analyst"])
    assert not is_exact_title("Data Management Analyst", ["Data Analyst"])

    postings = [Posting(id="1", title="Data Analyst", company="A", location="X"),
                Posting(id="2", title="Data Governance Analyst", company="B", location="X")]
    monkeypatch.setattr(llm, "structured", lambda *a, **k: BatchAnalysis(postings=[
        PostingAnalysis(ref="p1", relevant=False, seniority="mid", skills=[]),
        PostingAnalysis(ref="p2", relevant=False, seniority="mid", skills=[])]))
    result = analysis.analyse_batch(0, postings, "Data Analyst", "X", ["Data Analyst"], None)
    assert [a.relevant for a in result.postings] == [True, False]
    assert result.overridden == 1


def test_dedupe_keeps_different_seniorities_at_one_company():
    from scout.matching import fingerprint
    from scout.models import Posting

    junior = Posting(id="1", title="Data Analyst", company="Smiths", location="Bangalore")
    senior = junior.model_copy(update={"id": "2", "title": "Senior Data Analyst"})
    repost = junior.model_copy(update={"id": "3", "title": "Sr. Data Analyst"})
    assert fingerprint(junior) != fingerprint(senior)
    assert fingerprint(senior) == fingerprint(repost)
