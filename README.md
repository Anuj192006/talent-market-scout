# Talent Market Scout

A human-in-the-loop agent, built with **LangGraph** and **LangChain**, that turns a hiring request
such as *"Data Analyst, Bangalore"* into an evidence-backed talent market brief: how many jobs are
open, what they pay, which skills employers want, and how hard the role will be to hire.

> Status: the full pipeline works end to end (pauses, tool-calling fetch, broaden loop, parallel
> analysis, structured brief). Still to come: web UI, sample runs and the write-up.

## How it works

```
START -> intake --(clear?)--> plan_search -> approve_plan -> fetch_agent <-> tools
           ^   \--(no)--> clarify --+                               |
           +------------------------+                            collect
                                                                    |
                      broaden <--(too few, retries left)------------+
                         |                                          |
                         +--> fetch_agent            (enough / retries used up)
                                                                    v
                                                           prepare_analysis
                                   Send x N /                |                \ (no postings)
                       analyse_batch (LLM, parallel)    measure_skills         |
                                          \                  |                 /
                                                  aggregate -> write_brief -> END
```

| Node | What it does |
|---|---|
| `intake` | LLM interprets the request into a typed `HiringRequest` and decides if it is clear |
| `clarify` | **Pause** (`interrupt()`): shows 1-3 questions, resumes with the answers, loops back to `intake` (max 2 rounds; then it assumes and records the assumption) |
| `plan_search` | LLM drafts a `SearchPlan`: title variants, location, date range, target, skills to verify |
| `approve_plan` | **Pause**: the user approves or edits the plan before any API call |
| `fetch_agent` + `tools` | The model calls the `search_jobs` tool (Adzuna) and decides which queries and pages to run |
| `collect` | Deduplicates postings (API id, then title + company + location) and counts title-relevant ones |
| `broaden` | Too few postings: widens titles/dates, then location, **at most twice** |
| `analyse_batch` | One parallel branch per batch of 25 postings (`Send` API): relevance, seniority, skills |
| `measure_skills` | Parallel branch: counts candidate skills in the **full text** of real ads (see below) |
| `aggregate` | Pure Python: every number, every confidence tag and the hiring outlook |
| `write_brief` | LLM writes the wording only; Python assembles the brief and checks every number |

The two required decisions are conditional edges: `route_after_intake` (clarify or skip) and
`route_after_collect` (enough postings or broaden).

## Where the numbers come from

The rule of the design: **the LLM reads and writes; Python counts.** Every figure in the brief is
computed in [`scout/facts.py`](scout/facts.py) and [`scout/salary.py`](scout/salary.py), and every
insight carries the Adzuna ids of the postings behind it (`evidence_ids` in the JSON).

- **Demand:** relevant postings (judged by the LLM per posting), how recent they are, top employers
  (legal-suffix variants such as "Oracle" / "Oracle Corporation" merged).
- **Compensation:** only postings that *state* pay. Adzuna fills in an estimate when an ad has
  none (`salary_is_predicted`); those are excluded and counted. Hourly / daily / monthly pay is
  detected from the ad's own wording next to the salary figure ("₹40,000 per month", "12 LPA"),
  else from the size of the number, annualised, checked for plausibility, and outliers beyond
  3 × IQR are dropped. Median and middle 50% are then computed.
- **Skills:** Adzuna returns only a ~500-character snippet per ad, mostly company boilerplate, so
  counting skills in snippets badly undercounts: for Data Analyst, Bangalore, SQL appeared in 3 of
  48 snippets but Adzuna counts it in 32 of the 65 full ads.
  Adzuna's search, however, runs over the full ad. So the planner proposes skills to verify, the
  snippets add more candidates, and each candidate is **counted by Adzuna across the full text of
  every ad with the main title** in the same location and window. The LLM proposes, the API counts.
  Terms too generic to count honestly ("Testing", "AI") are never measured.

### Confidence tags

| Fact | High | Medium | Otherwise |
|---|---|---|---|
| Demand, recency, employers, pay disclosure | ≥ 50 relevant postings | ≥ 20 | Low |
| Salary | ≥ 20 postings stating pay **and** IQR ≤ 80% of median | ≥ 8 | Low |
| Skills (judged on the weakest listed skill) | in ≥ 15 postings **and** ≥ 25% of them | ≥ 6 | Low |

Facts are capped at Medium when the search had to be widened beyond the requested location.

### Hiring outlook

Demand per week = ads with the main title × share judged relevant ÷ weeks in the window.

| Outlook | Rule |
|---|---|
| Hard to fill | high demand (≥ 50/week) and ≥ 50% of postings ask for senior/lead; or medium demand and ≥ 60% |
| Competitive | high or medium demand (≥ 10/week) spread across many employers |
| Favourable | otherwise (low volume of openings) |

The reason line states the rule that fired with its numbers. These rules use demand-side signals
only: the jobs API has no data on candidate supply.

### The LLM cannot invent a number

The brief-writing model receives the computed facts and returns wording only (Pydantic
`BriefNarrative`). Before use, every number in its text is checked against the facts; a sentence
with an untraceable number is replaced by the computed statement and a warning is logged in the
run notes. Confidence, counts and evidence are always taken from the facts.

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your Groq and Adzuna keys
```

## Run

```bash
python -m scout.cli "Data Analyst, Bangalore"
python -m scout.cli "Engineer, Texas"                       # triggers the clarifying questions
python -m scout.cli "Data Analyst, Bangalore" --yes --out out/da   # auto-approve, save JSON + Markdown
```

A fresh run takes about 1-2 minutes, mostly deliberate waiting to stay inside free-tier limits;
repeated searches are served from the cache.

## Reliability and free-tier limits

- **Malformed LLM output:** gpt-oss models use Groq's strict JSON-schema mode; any output that still
  fails validation (locally or as a Groq 400) is retried on the same model with the error shown,
  then on the next model. Batch analysis falls back to rules per posting, so no posting is lost.
- **Groq:** a per-model token bucket waits *before* a call rather than hitting a 429; batches are
  spread across three models (each has its own limit); a persisted daily request cap.
- **Adzuna:** at least 3 s between calls, a persisted daily cap, a per-run cap, bounded retries with
  backoff on 429/5xx/timeouts, and a 24 h disk cache so repeated searches are free.
- **Tests** run fully offline against fakes and fail if anything touches the network.

```bash
python -m pytest -q
```
