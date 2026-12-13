# Talent Market Scout: write-up

## Architecture

One LangGraph `StateGraph` over a typed `ScoutState`: intake → (clarify) → plan → approve plan →
tool-calling fetch loop → collect → (broaden, at most twice) → parallel analysis → aggregate →
write brief. Both required decisions are conditional edges, so routing is visible in the graph.
Each node owns the fields it writes. Fields that parallel branches add to (`raw_postings`,
`fetch_log`, `batch_results`, `notes`) use additive reducers, so branches merge without
overwriting each other.

The main design choice: **the LLM reads and writes; Python counts.** The model interprets the
request, plans, chooses the API calls, judges each posting and words the brief. Every number,
confidence tag and the outlook are computed in plain Python from the postings, and each insight
carries the ids of its postings. A sentence from the model with a number not in the facts, or
demand wording that contradicts the computed level, is replaced by the computed statement.

Two findings from real runs shaped the analysis:
- **Skills:** Adzuna returns 500-character snippets, so SQL showed up in 3 of 48 Data Analyst
  ads. The model now only proposes skills, and Adzuna counts them over the full ad text: SQL is
  in 32 of 65.
- **Salaries:** half or more of UK and US salaries are Adzuna's own estimates (49% in London, 72%
  in Austin), so they are excluded and counted.

Analysis fans out with `Send`: batches of 25 postings go to three Groq models, which have separate
rate limits. Skill measurement runs alongside, and `aggregate` waits for all branches.

## Human-in-the-loop

Two pauses, both `interrupt()`:
1. **`clarify`** asks 1-3 targeted questions when the request is ambiguous ("Engineer, Texas":
   which kind of engineer, which part of Texas). The answers go into state and `intake` reads the
   request again. After two vague rounds it stops asking and records an assumption.
2. **`approve_plan`** shows the search plan before any API call. The user can approve it or edit
   the titles, location or dates. The country stays fixed at intake.

The `InMemorySaver` checkpointer stores state at each pause. The client resumes the same thread
with `Command(resume=...)`, and the paused node runs again from its top with the answer. Nodes do
nothing before `interrupt()`, so running them again is safe.

The Streamlit UI is a view of the checkpoint. It reads `get_state(thread)` and shows a form, a
"continue" button or the brief. A LangGraph `Store` keyed by user id remembers the preferred
currency and past runs across threads.

## Failure modes (honest)

- **Relevance varies between runs.** Over four runs on the same day, "Data Analyst, Bangalore"
  gave 38 to 49 relevant postings out of 61-64. The model judges snippets, and batches land on
  different models. At about 10 postings a week the outlook sits on a threshold, so it flipped
  between Favourable and Competitive.
- **The outlook is a heuristic.** It uses demand only, because there is no supply data, and its
  thresholds are hand-set, not validated against real hiring outcomes.
- **The model breaks rules.** It wrote "demand is high" over low-demand facts despite the prompt,
  and it counted "Data Engineering Manager" ads as Data Engineer ads. Wording is now checked in
  code and the prompt is stricter, but other errors of judgement can still get through.
- **Data limits.** India coverage is thin, and only 3-8% of Indian ads state pay, so salary
  figures there are tagged Low. Duplicate detection is heuristic. Skill shares mean "mentioned
  anywhere in the ad".
- **Found by reading output, not by tests.** Each of these is fixed and now has a test:
  - a salary read as INR 93 million, from an unrelated "per day" phrase;
  - "Oracle" and "Oracle Corporation" counted as two employers;
  - a Senior and a plain Data Analyst ad at one company merged into one;
  - our API app ID leaking into ad links.

## What's next

- **Stable relevance:** score each posting with two models and send disagreements to a third,
  cache judgements per posting id, and measure precision on a hand-labelled set.
- **Calibrated outlook:** add a supply signal (candidate counts, time-to-fill from an ATS) and fit
  the thresholds to past outcomes.
- **Durable state:** a Postgres checkpointer and store, plus login, so pauses and preferences
  survive restarts and belong to real users.
- **Coverage:** a second jobs source with cross-source deduplication, and trends over time for the
  same role.
