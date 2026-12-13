"""Web UI for the Talent Market Scout.

    streamlit run streamlit_app.py

It drives the same compiled graph as the CLI. Each request is one thread. The page is a view
of that thread's checkpoint: on every rerun it reads ``graph.get_state(thread)`` and shows
- a form, if the graph is paused at an ``interrupt()`` (clarifying questions or plan approval);
  submitting the form resumes the thread with ``Command(resume=...)``;
- a "continue" button, if a run was cut off midway (the checkpoint knows where it stopped);
- the brief, once the graph has finished.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import date
from pathlib import Path

import streamlit as st

# On Streamlit Community Cloud the keys come from the app's Secrets; copy them into the
# environment before `scout` reads its settings. Locally the .env file is used instead.
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, str):
            os.environ.setdefault(_k, _v)
except Exception:  # no secrets file: running locally
    pass

from langgraph.types import Command  # noqa: E402

from scout import memory  # noqa: E402
from scout.brief import MarketBrief  # noqa: E402
from scout.config import settings  # noqa: E402
from scout.facts import fmt_money  # noqa: E402
from scout.graph import build_graph  # noqa: E402
from scout.render import render_markdown  # noqa: E402
from scout.state import ScoutContext  # noqa: E402

SAMPLES = Path(__file__).parent / "samples"
EXAMPLES = ["Data Analyst, Bangalore", "Engineer, Texas", "Data Engineer, London, salaries in USD"]
RUNS_PER_SESSION = int(os.getenv("SCOUT_UI_RUNS_PER_SESSION", "5"))  # protects the free API tiers

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")


@st.cache_resource
def resources():
    """One graph and one store for the whole server (every browser session shares them;
    sessions are kept apart by their thread ids and user ids)."""
    store = memory.open_store()
    return build_graph(store=store), store


graph, store = resources()
ss = st.session_state
ss.setdefault("thread_id", None)
ss.setdefault("log", [])
ss.setdefault("runs", 0)
ss.setdefault("sample", None)


# ------------------------------------------------------------------ progress lines
def describe(node: str, value) -> list[str]:
    """One or more human-readable lines for a node's state update."""
    if isinstance(value, list):  # the tool node returns one update per tool call
        return [line for v in value for line in describe(node, v)]
    v = value or {}
    if node == "intake" and v.get("request"):
        r = v["request"]
        line = f"Read the request as **{r.role}** in **{r.location}** ({(r.country_code or '?').upper()})"
        return [line + (": needs a few details" if v.get("pending_questions") else "")]
    if node == "clarify":
        return ["Got your answers; re-reading the request"]
    if node == "plan_search" and v.get("search_plan"):
        return [f"Planned a search for {', '.join(v['search_plan'].title_variants)}"]
    if node == "tools":
        return [f"Searched Adzuna for “{c.what}” in {c.where or 'the whole country'} (page {c.page}): "
                + (f"error: {c.error}" if c.error else f"{c.returned} postings, {c.new_unique} new"
                   + (" (cached)" if c.from_cache else ""))
                for c in v.get("fetch_log", [])]
    if node == "collect":
        return [f"Kept {len(v.get('postings', []))} unique postings; {v.get('relevant_count', 0)} match the role"]
    if node == "broaden":
        return [n for n in v.get("notes", [])] or ["Broadened the search"]
    if node == "prepare_analysis":
        return ["Split the postings into batches for parallel analysis"]
    if node == "analyse_batch":
        return [f"Analysed batch {b.batch_id + 1} ({len(b.postings)} posting{'s' * (len(b.postings) != 1)}) with {b.model}"
                + (" (fell back to rules)" if b.error else "") for b in v.get("batch_results", [])]
    if node == "measure_skills":
        return [f"Counted {len(v.get('skill_checks', []))} skills in the full text of the ads"]
    if node == "aggregate":
        return ["Computed every figure, confidence tag and the outlook in Python"]
    if node == "write_brief":
        return ["Wrote the brief and checked every number in it"]
    return []


def advance(payload) -> None:
    """Run the graph until it pauses or finishes, streaming progress; then redraw the page."""
    config = {"configurable": {"thread_id": ss.thread_id}}
    context = ScoutContext(user_id=ss.user_id)
    with st.status("The agent is working (1-2 minutes for a fresh search)…", expanded=True) as status:
        try:
            for update in graph.stream(payload, config, context=context, stream_mode="updates"):
                for node, value in update.items():
                    if node == "__interrupt__":
                        continue
                    for line in describe(node, value):
                        ss.log.append(line)
                        st.markdown(f"- {line}")
        except Exception as exc:  # show the error; the checkpoint keeps the progress so far
            status.update(label="Stopped with an error", state="error")
            st.error(f"{type(exc).__name__}: {exc}")
            st.stop()
    st.rerun()


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("You")
    ss.user_id = st.text_input("Name or user id", value=ss.get("user_id", "guest"),
                               help="Your preferences are remembered under this id (LangGraph Store).").strip() or "guest"
    prefs = memory.get_preferences(store, ss.user_id)
    options = ["Local currency"] + memory.CURRENCIES
    current = prefs.get("currency")
    choice = st.selectbox("Show pay in", options, index=options.index(current) if current in options else 0,
                          help="Remembered across runs. You can also just write it in a request, e.g. 'salaries in USD'.")
    wanted = None if choice == "Local currency" else choice
    if wanted != current:
        memory.save_preferences(store, ss.user_id, currency=wanted)
        st.toast("Preference saved")

    history = memory.recent_runs(store, ss.user_id)
    if history:
        st.subheader("Your recent runs")
        for h in history:
            st.caption(f"{h['role']}, {h['location']}: {h['outlook']} ({h['relevant_postings']} postings)")

    st.divider()
    samples = sorted(p.parent.name for p in SAMPLES.glob("*/brief.json"))
    if samples:
        st.subheader("Saved sample runs")
        picked = st.selectbox("Open a sample (no API calls)", ["-"] + samples)
        if picked != "-" and st.button("Open sample"):
            ss.sample, ss.thread_id, ss.log = picked, None, []
            st.rerun()

    st.divider()
    usage = {}
    try:
        usage = json.loads((settings.cache_dir / "usage.json").read_text()).get(date.today().isoformat(), {})
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    st.caption(f"API calls today: Adzuna {usage.get('adzuna', 0)}/{settings.adzuna_daily_cap}, "
               f"Groq {sum(v for k, v in usage.items() if k.startswith('groq'))}. "
               f"Runs this session: {ss.runs}/{RUNS_PER_SESSION}.")


# ------------------------------------------------------------------ brief view
def show_brief(brief: MarketBrief, markdown: str) -> None:
    sb = brief.recommendations.salary_band
    rating = brief.hiring_outlook.rating
    icon = {"Favourable": "🟢", "Competitive": "🟠", "Hard to fill": "🔴"}[rating]
    cols = st.columns(4)
    cols[0].metric("Hiring outlook", f"{icon} {rating}")
    cols[1].metric("Relevant postings", brief.run_notes.relevant_postings)
    cols[2].metric("Median pay (rounded)", fmt_money(sb.median, sb.currency) if sb else "n/a",
                   help=sb.basis if sb else "Too few postings state a salary.")
    cols[3].metric("Lead skills", ", ".join(brief.recommendations.lead_skills[:3]) or "n/a")
    if sb and sb.converted:
        c = sb.converted
        st.caption(f"In {c.currency}: about {fmt_money(c.low, c.currency)} to {fmt_money(c.high, c.currency)}, "
                   f"median {fmt_money(c.median, c.currency)} (1 {sb.currency} = {c.rate:g} {c.currency}, "
                   f"{c.source}, {c.rate_date}).")

    tab_brief, tab_evidence, tab_json = st.tabs(["Brief", "Evidence postings", "JSON"])
    with tab_brief:
        # The Markdown uses <details> blocks; show them as plain headings instead of raw HTML
        # (posting titles come from the web, so we never render untrusted HTML).
        safe = markdown.replace("<details><summary>", "**").replace("</summary>", "**").replace("</details>", "")
        st.markdown(safe)
    with tab_evidence:
        st.dataframe([e.model_dump() for e in brief.evidence], hide_index=True,
                     column_config={"url": st.column_config.LinkColumn("Ad", display_text="open")})
    with tab_json:
        st.json(brief.model_dump(mode="json"), expanded=1)
    c1, c2, _ = st.columns([1, 1, 2])
    slug = f"{brief.role}-{brief.location}".lower().replace(" ", "-").replace(",", "")
    c1.download_button("Download JSON", brief.model_dump_json(indent=2), f"{slug}.json", "application/json")
    c2.download_button("Download Markdown", markdown, f"{slug}.md", "text/markdown")


# ------------------------------------------------------------------ main
st.title("🔎 Talent Market Scout")
st.caption("Turns a hiring request into a market brief from real job postings (Adzuna). "
           "The agent asks when a request is ambiguous and shows you its search plan before it searches.")

if ss.sample:
    folder = SAMPLES / ss.sample
    brief = MarketBrief.model_validate_json((folder / "brief.json").read_text())
    st.info(f"Saved sample run **{ss.sample}** (generated {brief.run_notes.generated_at}).")
    show_brief(brief, render_markdown(brief))
    if st.button("Back to a new request"):
        ss.sample = None
        st.rerun()
    st.stop()

if ss.thread_id is None:
    with st.form("request"):
        text = st.text_input("Hiring request", placeholder="e.g. Data Analyst, Bangalore")
        st.caption("Try: " + " · ".join(f"*{e}*" for e in EXAMPLES))
        review = st.checkbox("Let me review the search plan before it searches", value=True)
        go = st.form_submit_button("Scout the market", type="primary")
    if go:
        if not text.strip():
            st.warning("Type a role and a location, e.g. 'Data Analyst, Bangalore'.")
        elif ss.runs >= RUNS_PER_SESSION:
            st.warning("This session has used its runs (the app runs on free API tiers). Open a saved sample instead.")
        else:
            ss.thread_id, ss.log = str(uuid.uuid4()), []
            ss.runs += 1
            advance({"raw_request": text.strip(), "auto_approve_plan": not review})
    st.stop()

# A thread exists: show whatever its checkpoint says comes next.
config = {"configurable": {"thread_id": ss.thread_id}}
snap = graph.get_state(config)
st.markdown(f"**Request:** {snap.values.get('raw_request', '')}")
if ss.log:
    with st.expander("What the agent did", expanded=not snap.values.get("brief")):
        st.markdown("\n".join(f"- {line}" for line in ss.log))

if snap.interrupts:
    pause = snap.interrupts[0].value
    if pause["kind"] == "clarify":
        st.subheader("A few questions first")
        st.caption("The request is ambiguous; the run is paused here and resumes with your answers.")
        with st.form("clarify"):
            answers = [st.text_input(q, key=f"q{i}") for i, q in enumerate(pause["questions"])]
            submitted = st.form_submit_button("Continue", type="primary")
        if submitted:
            advance(Command(resume=answers))  # one answer per question, in order
    else:
        plan = pause["plan"]
        st.subheader("Search plan: approve or edit")
        st.caption("Nothing has been fetched yet. Edit anything below, or approve as is.")
        st.markdown(f"*{plan['rationale']}*")
        with st.form("plan"):
            titles = st.text_input("Job titles (comma separated, up to 4)", ", ".join(plan["title_variants"]))
            where = st.text_input("Location (empty = whole country)", plan["where"])
            days = st.slider("Postings from the last N days", 7, 90, int(plan["max_days_old"]))
            st.caption(f"Country: {plan['country_code'].upper()} (fixed at intake). "
                       f"Skills to check: {', '.join(plan.get('expected_skills', [])) or 'n/a'}")
            submitted = st.form_submit_button("Search", type="primary")
        if submitted:
            edits = {}
            new_titles = [t.strip() for t in titles.split(",") if t.strip()][:4]
            if new_titles and new_titles != plan["title_variants"]:
                edits["title_variants"] = new_titles
            if where.strip() != plan["where"]:
                edits["where"] = where.strip()
            if days != plan["max_days_old"]:
                edits["max_days_old"] = days
            advance(Command(resume={"action": "edit", "plan": edits} if edits else {"action": "approve"}))
elif snap.next:
    st.warning("This run stopped before it finished. The checkpoint remembers where it was.")
    if st.button("Continue the run", type="primary"):
        advance(None)  # resume from the last checkpoint on the same thread
elif snap.values.get("brief"):
    show_brief(snap.values["brief"], snap.values.get("brief_markdown", ""))

if st.button("New request"):
    ss.thread_id, ss.log = None, []
    st.rerun()
