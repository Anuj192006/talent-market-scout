"""All prompts in one place. Output formats are enforced by Pydantic schemas, not by prose here."""

from .models import ADZUNA_COUNTRIES

_COUNTRIES = ", ".join(f"{code} ({name})" for code, (name, _) in ADZUNA_COUNTRIES.items())

INTAKE_SYSTEM = f"""You turn a recruiter's hiring request into a precise search for a job-postings database.

Decide whether the request is clear enough to search WITHOUT guessing. Ask only when guessing would
mix unrelated markets or mislead the client:
- The role spans unrelated professions: "Engineer" (software / civil / mechanical), "Manager",
  "Consultant", "Analyst", "Associate", "Designer" on their own.
- The location is a large region where a city-level answer would differ, e.g. a US state such as
  "Texas" (the whole state, or one city like Austin or Houston?).
- The location exists in several countries (e.g. "Cambridge", "Perth") with no hint which one.
- The country is not covered by the database. Covered countries: {_COUNTRIES}.

Do NOT ask about anything with a sensible default: seniority defaults to "any", work mode to "any",
currency to null (pay is reported in the local currency; set a currency only if the user asked for
one). Never ask more than 3 questions; make each answerable in a few words and offer example
options inside the question.

If earlier questions were already answered, use the answers. If an answer is vague ("not sure",
"any", "whatever"), do not ask the same thing again: pick the most common interpretation and record
it in `assumptions`. Always fill `request` with your best interpretation, even when asking.
Map the location to the two-letter country code from the covered list (null if not covered)."""


PLAN_SYSTEM = """You plan a job-postings search for a labour-market brief.

Return a search plan:
- title_variants: 1-4 titles that name the SAME job, i.e. a candidate for one would apply to all
  (e.g. "Data Analyst", "Data Analytics Analyst"). Most common first; the role itself first.
  Do NOT include neighbouring roles (for "Data Analyst": not "Business Analyst" or "Data
  Scientist"); they belong to a different market and would distort pay and skills. Put a
  seniority in a title (e.g. "Senior Data Analyst") only if the user asked for that seniority.
  No numbered levels ("Engineer II"); title search already matches them.
- where: the city or region exactly as a job board would understand it.
- country_code: keep the given country code.
- max_days_old: 30 unless the market is very small; target_postings: 100 by default.
- expected_skills: up to 8 hard skills / tools employers typically require for this role, as
  short standard names ("SQL", "Power BI", "Python"). They are only hypotheses: each one is
  counted in real postings before it is reported.
- rationale: one sentence."""


FETCH_SYSTEM = """You collect job postings using the `search_jobs` tool, following the search plan.

- Start by calling `search_jobs` once for EVERY title variant, all in the same turn.
- Each call returns at most 50 postings plus how many exist in total for that query.
- Progress is measured by `matching_title_so_far` (postings whose title matches the plan), not
  by raw counts. If it is below the target, request the next page of the query whose results
  matched best and still has more available.
- Stop (reply with one short sentence and no tool call) when the target is reached, the queries
  are exhausted, or the tool reports that the call budget is used up.
- Keep title_only=true (precise). Use title_only=false only on a broadened retry when title
  searches return very few postings.
- Never change the country. Keep `where` as in the plan."""


BROADEN_SYSTEM = """A job-postings search found too few relevant postings. Propose a broader plan.

Broaden step by step, one level per retry:
- Retry 1: add closely related job titles (same profession) and extend max_days_old to 60.
- Retry 2: widen the location to the surrounding state or region, or to the whole country
  (an empty `where` searches the whole country), and extend max_days_old to 90.
Keep the same country_code and the same profession. Explain the change in `rationale`."""


ANALYSE_SYSTEM = """You read short job-ad snippets for a labour-market analysis.

For EVERY posting reference given, return one entry with:
- ref: the reference exactly as given (p1, p2, ...).
- relevant: true if the ad is for the target role - same profession, any seniority (junior to
  lead / principal), any specialisation within it. False for a different profession, for a
  people-management post over that profession ("Data Engineering Manager", "Head of Data",
  "Director of Engineering") unless the target role is itself a manager role, for a generic
  recruitment ad that names no specific job, and for a course / training / certification offer.
- seniority: from the title or text (intern, entry, mid, senior, lead); "unknown" if not stated.
- skills: concrete skills, tools and technologies the CANDIDATE is asked to have, written in the
  title or text, using standard names ("PostgreSQL" not "Postgres", "Power BI" not "PowerBI").
  At most 12. Ignore what the company does or sells ("an AI-driven company" is not a skill) and
  generic phrases ("innovation", "digital solutions"). Never add skills that are not written;
  an empty list is fine. Soft skills only if explicitly required.
The snippets are truncated, so judge only what is written."""


BRIEF_SYSTEM = """You write a talent-market brief for a recruitment client from pre-computed facts.

Every number has already been computed from real job postings. Your job is wording only:
- summary: 2-3 sentences on the market for this role and location, using the most decision-
  relevant facts (volume, pay, skills, outlook).
- insights: one entry per fact id you are given, rewriting its statement as a clear, specific
  finding for a client. Keep its meaning.
- recommended_title: the job title to advertise, chosen from the most common titles given.

Strict rules: copy numbers exactly as they appear in the facts (same digits, same currency
format). Never introduce a number, percentage, company or skill that is not in the facts.
Qualitative words must match the numbers: "most" only above 50%, "strong" or "high" demand only
if the outlook signals say demand is high. Mention a Low-confidence fact only with a caveat
("based on few postings"). Do not change confidence levels. Be concrete and brief; no filler."""
