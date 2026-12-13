# Talent Market Scout

A human-in-the-loop agent, built with **LangGraph** and **LangChain**, that turns a hiring request
such as *"Data Analyst, Bangalore"* into an evidence-backed talent market brief: how many jobs are
open, what they pay, which skills employers ask for, and how hard the role will be to hire.

- **Sample runs:** [`samples/`](samples/) (a clear request and an ambiguous one)
- **Write-up:** [`WRITEUP.md`](WRITEUP.md) (architecture, human-in-the-loop, failure modes, next steps)
- **Live app:** https://talent-market-scout-pkp3wbqylvk6syqxgsbxvn.streamlit.app/ (Streamlit Community Cloud)

The agent asks when a request is ambiguous, shows its search plan for approval before it fetches,
searches the Adzuna jobs API through tool calling, analyses postings in parallel batches, and
returns a Pydantic-structured brief (JSON + Markdown) where every number traces back to real postings.

## The graph

```mermaid
graph TD
    START([start]) --> intake
    intake -. "unclear" .-> clarify
    clarify -- "pause: interrupt()<br/>resume: Command(resume=answers)" --> intake
    intake -. "clear" .-> plan_search
    intake -. "country not covered" .-> aggregate
    plan_search --> approve_plan
    approve_plan -- "pause: approve or edit plan" --> fetch_agent
    fetch_agent -. "tool calls" .-> tools["tools (search_jobs)"]
    tools --> fetch_agent
    fetch_agent -. "done" .-> collect
    collect -. "too few, retries left (max 2)" .-> broaden
    broaden --> fetch_agent
    collect -. "enough / retries used" .-> prepare_analysis
    prepare_analysis -. "Send x N" .-> analyse_batch
    prepare_analysis -. "parallel" .-> measure_skills
    prepare_analysis -. "no postings" .-> aggregate
    analyse_batch --> aggregate
    measure_skills --> aggregate
    aggregate --> write_brief
    write_brief --> END([end])
```

Dotted arrows are conditional edges (routing functions in [`scout/nodes.py`](scout/nodes.py));
the graph is built in [`scout/graph.py`](scout/graph.py).

| Node | What it does |
|---|---|
| `intake` | LLM interprets the request into a typed `HiringRequest` and decides whether it is clear. Applies the user's remembered currency (Store). |
| `clarify` | **Pause 1** (`interrupt()`): shows 1-3 targeted questions; resumes with the answers and loops back to `intake`. At most 2 rounds, then it assumes and records the assumption. |
| `plan_search` | LLM drafts a `SearchPlan`: title variants, location, date range, target count, skills to verify. |
| `approve_plan` | **Pause 2**: the user approves or edits the plan before any API call (skippable with `--yes`). |
| `fetch_agent` + `tools` | The model, with the `search_jobs` `@tool` bound, decides which queries and pages to run; `ToolNode` executes them. |
| `collect` | Deduplicates (API id; title + company + location; title + location + exact stated pay) and counts title-relevant postings. |
| `broaden` | Too few relevant postings: widens titles/dates, then location. **At most twice**, then continues and says so. |
| `analyse_batch` | One parallel branch per batch of 25 postings (`Send` API), spread over three models: relevance, seniority, skills. |
| `measure_skills` | Parallel branch: counts candidate skills in the **full text** of real ads (see below). |
| `aggregate` | Pure Python: every number, every confidence tag and the hiring outlook. |
| `write_brief` | LLM writes the wording only; Python assembles the brief and checks it. |

The two required routing decisions are the conditional edges `route_after_intake` (clarify or
skip) and `route_after_collect` (enough postings or broaden).

### State

One `TypedDict` ([`scout/state.py`](scout/state.py)), commented field by field. Fields that several
nodes or parallel branches add to use reducers: `qa_log`, `raw_postings`, `fetch_log`,
`batch_results` and `notes` (`operator.add`), `messages` (`add_messages`). Everything else is
overwritten by the node that owns it. Per-run data that is not state (the user id) travels as
run context (`context_schema=ScoutContext`).

## Human in the loop

Both pauses use `interrupt()` with a JSON payload (`{"kind": "clarify", "questions": [...]}` or
`{"kind": "approve_plan", "plan": {...}}`). A checkpointer (`InMemorySaver`) stores the state at
the pause; the caller resumes **the same thread** with `Command(resume=...)` and the node re-runs
from its top with the answer. Nodes have no side effects before `interrupt()`, so re-running is safe.

- **CLI** ([`scout/cli.py`](scout/cli.py)): a loop that streams the graph, prints the pause, reads
  the answer and resumes.
- **Web UI** ([`streamlit_app.py`](streamlit_app.py)): the page is a view of the thread's checkpoint.
  On each rerun it calls `graph.get_state(thread)`: a pending interrupt shows a form, an unfinished
  run shows "Continue the run" (resume from the last checkpoint), a finished run shows the brief.

## Long-term memory (LangGraph Store)

The checkpointer remembers one run; a SQLite-backed `Store` ([`scout/memory.py`](scout/memory.py))
remembers the **user** across runs, keyed by user id:

- `("users", id, "preferences")`: the preferred currency. Ask once ("Data Engineer, London,
  salaries in USD") and later runs show pay in USD too. It can also be set in the web UI's sidebar.
- `("users", id, "history")`: one entry per finished run (shown as "Your recent runs").

The LLM proposes a currency from the request, but it is saved only if the user's own words name it.
Pay is always computed in the currency the postings pay in; the band is then converted for display
at the ECB reference rate (frankfurter.dev, cached a day), labelled with the rate and its date.

## Where the numbers come from

The rule of the design: **the LLM reads and writes; Python counts.** Every figure is computed in
[`scout/facts.py`](scout/facts.py) and [`scout/salary.py`](scout/salary.py), and every insight
carries the Adzuna ids of the postings behind it (`evidence_ids` in the JSON).

- **Demand:** relevant postings (the LLM judges each posting; a posting titled exactly as the role
  is always kept), how recent they are, top employers (legal-suffix variants merged).
- **Compensation:** only postings that *state* pay. Adzuna fills in an estimate when an ad has
  none (`salary_is_predicted`); those are excluded and counted. Hourly / daily / monthly pay is
  detected from the ad's wording next to the salary figure ("₹40,000 per month", "12 LPA"), else
  from the size of the number; values are annualised, checked for plausibility, and outliers beyond
  3 × IQR are dropped. Then median and middle 50%.
- **Skills:** Adzuna returns only a ~500-character snippet per ad, mostly company boilerplate, so
  counting skills in snippets badly undercounts (Data Analyst, Bangalore: SQL in 3 of 48 snippets,
  but in 32 of the 65 full ads). Adzuna's search runs over the full ad, so the planner proposes
  skills, the snippets add candidates, and each candidate is **counted by Adzuna across the full
  text of every ad with the main title** in the same location and window. Terms too generic to
  count honestly ("Testing", "AI") are never measured.

### Confidence tags

| Fact | High | Medium | Otherwise |
|---|---|---|---|
| Demand, recency, employers, pay disclosure | ≥ 50 relevant postings | ≥ 20 | Low |
| Salary | ≥ 20 postings stating pay **and** IQR ≤ 80% of median | ≥ 8 | Low |
| Skills (judged on the weakest listed skill) | in ≥ 15 postings **and** ≥ 25% of them | ≥ 6 | Low |

Facts are capped at Medium when the search had to be widened beyond the requested location.
Every insight states the reason for its tag.

### Hiring outlook

Weekly demand = Adzuna's count of ads with the main title × share of our sample judged relevant
÷ weeks in the window.

| Outlook | Rule |
|---|---|
| Hard to fill | high demand (≥ 50/week) and ≥ 50% of postings ask for senior/lead; or medium demand and ≥ 60% |
| Competitive | high or medium demand (≥ 10/week) spread across many employers |
| Favourable | otherwise (few openings) |

The reason line names the rule that fired and shows its numbers. Only demand-side signals are
used: the jobs API has no data on candidate supply.

### The LLM cannot invent a number

The brief-writing model gets the computed facts and returns wording only (Pydantic
`BriefNarrative`). Before use, Python checks that every number in its text appears in the facts
and that its description of demand ("strong demand", "few openings") matches the computed level.
A sentence that fails is replaced by the computed statement, and a warning is added to the run
notes. Confidence, counts and evidence always come from the facts.

## Setup

Python 3.11+.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your Groq and Adzuna keys (both free)
```

Keys: [Groq](https://console.groq.com/keys) and [Adzuna](https://developer.adzuna.com).
`.env` is git-ignored; never commit it.

## Run

**Web UI**

```bash
streamlit run streamlit_app.py
```

**CLI**

```bash
python -m scout.cli "Data Analyst, Bangalore"                 # asks you to approve the plan
python -m scout.cli "Engineer, Texas"                         # asks clarifying questions first
python -m scout.cli "Data Analyst, Bangalore" --yes --out out/da    # auto-approve; save JSON + Markdown
python -m scout.cli "Engineer, Texas" --yes --answers "Software engineer | Austin"   # scripted answers
python -m scout.cli "Data Engineer, London, salaries in USD" --user asha   # saves asha's currency
```

A fresh run takes about 1-2 minutes, mostly deliberate waiting to stay inside free-tier rate
limits; repeated searches are served from a 24 h cache and take seconds.

**Tests** (offline: they fail if anything touches the network)

```bash
python -m pytest -q
```

### Deploy (Streamlit Community Cloud)

1. On [share.streamlit.io](https://share.streamlit.io), create an app from this repository,
   branch `main`, main file `streamlit_app.py`, Python 3.11.
2. In *Advanced settings → Secrets*, add:
   ```toml
   GROQ_API_KEY = "..."
   ADZUNA_APP_ID = "..."
   ADZUNA_APP_KEY = "..."
   ```
The app copies these secrets into the environment at start-up. Each browser session can start
5 runs (`SCOUT_UI_RUNS_PER_SESSION`), and the daily API caps below apply to the whole app.

## Reliability and free-tier limits

- **Malformed LLM output:** gpt-oss models use Groq's strict JSON-schema mode; output that still
  fails validation is retried on the same model with the error shown, then on the next model.
  If every model fails, each step has a deterministic fallback: literal request parse, default
  plan, plan-driven fetch, rule-based posting analysis, template brief.
- **Groq:** a per-model token bucket waits *before* a call instead of hitting a 429; batches are
  spread across three models (each has its own limit); a persisted daily request cap.
- **Adzuna:** ≥ 3 s between calls, a daily cap, a per-run cap, bounded retries with backoff on
  429 / 5xx / timeouts, and a 24 h disk cache. API errors are recorded in the run notes, never crash the run.
- **Edge cases covered by tests:** ambiguous requests, vague answers, unsupported countries,
  zero or too few postings (broaden at most twice), more than 200 postings (batched), API errors,
  daily caps reached, LLM outage, invented numbers or wording in the brief.

Settings (all optional) are listed in [`.env.example`](.env.example).

## Project layout

```
scout/
  graph.py      the StateGraph: nodes, edges, checkpointer, store
  state.py      ScoutState (typed state) and ScoutContext (run context)
  nodes.py      every node and routing function
  tools.py      search_jobs, the @tool the model calls
  prompts.py    all prompts
  models.py     Pydantic models for requests, plans, postings, LLM outputs
  llm.py        Groq gateway: structured output, retries, model fallback, rate limits
  jobs_api.py   Adzuna client: cache, caps, spacing, retries
  analysis.py   batching, per-posting analysis, full-text skill measurement
  facts.py      every number, confidence tag and the outlook (no LLM)
  salary.py     pay period detection, annualising, outliers, statistics
  skills.py     skill-name normalisation and dictionary
  matching.py   title matching and deduplication
  brief.py      brief models, assembly and the wording checks
  render.py     Markdown rendering
  memory.py     long-term memory (LangGraph Store)
  fx.py         exchange rates for the preferred currency
  cli.py        command-line runner
streamlit_app.py  web UI
samples/          two real runs
tests/            offline tests
```

## Known limitations

- **Run-to-run variation.** The LLM judges relevance from a 500-character snippet, and its
  judgements vary between runs (Data Analyst, Bangalore: 38 to 49 relevant of 61-64 postings
  over four runs on the same day). Near a threshold the outlook can flip (about 10 postings a week is the
  Favourable / Competitive boundary).
- **The outlook is a demand-side heuristic.** There is no candidate-supply data, and the
  thresholds are hand-set, not calibrated against real hiring outcomes.
- **Coverage depends on Adzuna.** India is thin (65 Data Analyst ads in Bangalore over 30 days)
  and few Indian ads state pay (3-8%), so Indian salary figures are usually Low confidence.
- **Skill shares** count ads that *mention* a skill anywhere in the text (Adzuna's phrase search),
  over all ads with the main title, which is close to but not exactly the relevant set. Only
  candidate skills are measured, so a common skill nobody proposed can be missing.
- **Seniority** comes from titles and snippets; many postings do not state a level.
- **Deduplication** is heuristic: the same job cross-posted with a different title survives.
- **Memory on the hosted app** is a SQLite file that resets when the app restarts, and the user id
  is self-declared (no login). Paused runs live in memory (`InMemorySaver`) and do not survive a
  restart either; a SQLite or Postgres checkpointer would fix that.
- **Speed.** 1-2 minutes for a fresh search, set by free-tier rate limits rather than computation.
