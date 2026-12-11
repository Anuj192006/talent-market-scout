# Talent Market Scout

A human-in-the-loop agent, built with **LangGraph** and **LangChain**, that turns a hiring request
such as *"Data Analyst, Bangalore"* into an evidence-backed talent market brief: how many jobs are
open, what they pay, which skills employers want, and how hard the role will be to hire.

> Status: work in progress. The graph, both pauses, tool-calling fetch and broaden loop work end
> to end; market analysis and the structured brief are being built next.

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
                                                                 report -> END
```

| Node | What it does |
|---|---|
| `intake` | LLM interprets the request into a typed `HiringRequest` and decides if it is clear |
| `clarify` | **Pause** (`interrupt()`): shows 1-3 questions, resumes with the answers, loops back to `intake` (max 2 rounds) |
| `plan_search` | LLM drafts a `SearchPlan`: title variants, location, date range, target |
| `approve_plan` | **Pause**: the user approves or edits the plan before any API call |
| `fetch_agent` + `tools` | The model calls the `search_jobs` tool (Adzuna) and decides which queries and pages to run |
| `collect` | Deduplicates postings (API id, then title + company + location) and counts title-relevant ones |
| `broaden` | Too few postings: widens titles/dates, then location, at most twice |

The two routing decisions (clarify or skip; enough postings or fetch again) are conditional edges.

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your Groq and Adzuna keys
```

## Run

```bash
python -m scout.cli "Data Analyst, Bangalore"
python -m scout.cli "Engineer, Texas"        # triggers the clarifying questions
python -m scout.cli "Data Analyst, Bangalore" --yes   # auto-approve the search plan
```

## Staying inside free API limits

Protection is on by default, including in development:

- **Groq**: a per-model token bucket (6,500 of the 8,000 tokens/minute) waits *before* a call
  rather than hitting a 429; a persisted daily request cap; optional disk cache of LLM answers.
- **Adzuna**: a minimum gap of 3 s between calls, a persisted daily cap, a per-run cap, bounded
  retries with backoff on 429/5xx/timeouts, and a 24 h disk cache so repeated searches are free.
- **Tests** run fully offline against fakes and fail if anything touches the network.

```bash
python -m pytest -q
```
