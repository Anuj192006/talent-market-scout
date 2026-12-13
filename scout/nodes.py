"""Graph nodes (functions of state -> partial state update) and the routing functions."""

from __future__ import annotations

import logging

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.runtime import Runtime
from langgraph.types import Send, interrupt

from . import analysis, fx, llm, memory, prompts
from .brief import BriefNarrative, add_conversion, assemble_brief, facts_for_prompt
from .config import settings
from .facts import build_facts
from .matching import fingerprint, pay_fingerprint, title_matches
from .models import ADZUNA_COUNTRIES, QA, HiringRequest, IntakeAssessment, Posting, SearchPlan
from .render import render_markdown
from .state import BatchTask, ScoutContext, ScoutState
from .tools import search_jobs

log = logging.getLogger(__name__)

MAX_TOOL_CALLS_PER_TURN = 4
MAX_FETCH_TURNS = 6  # the per-run API call cap still bounds the total


# ============================================================================ 1. intake
def intake(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    """Interpret the request (plus any answers so far) and decide whether we must ask."""
    qa = state.get("qa_log", [])
    rounds = state.get("clarification_rounds", 0)
    context = [f"Hiring request: {state['raw_request']!r}"]
    if qa:
        context.append("Answers to earlier clarifying questions:")
        context += [f"- Q: {x.question}\n  A: {x.answer}" for x in qa]
    if rounds >= settings.max_clarification_rounds:
        context.append("You may not ask any more questions: set is_clear=true and record assumptions.")

    try:
        result = llm.structured(
            IntakeAssessment,
            [SystemMessage(prompts.INTAKE_SYSTEM), HumanMessage("\n".join(context))],
            max_tokens=1200,
        )
    except llm.LLMError as exc:
        # Without the LLM we cannot interpret free text; take "role, location" literally.
        role, _, location = state["raw_request"].partition(",")
        result = IntakeAssessment(
            request=HiringRequest(role=role.strip() or state["raw_request"], location=location.strip()),
            is_clear=True,
            assumptions=["The language model was unavailable, so the request was taken literally."],
        )
        log.warning("Intake fell back to a literal parse: %s", exc)

    request = result.request
    if request.country_code:
        request.country_code = request.country_code.lower()
    questions = [q for q in result.questions if q.strip()][:3] if not result.is_clear else []
    if not result.is_clear and not questions:
        result.assumptions.append("The request looked ambiguous but no useful question could be formed.")
    if rounds >= settings.max_clarification_rounds:
        questions = []  # hard stop: never pause more than twice
    user_text = " ".join([state["raw_request"]] + [x.answer for x in qa])
    assumptions = result.assumptions + _apply_currency_preference(request, user_text, runtime)

    return {"request": request, "pending_questions": questions, "assumptions": assumptions}


def _memory(runtime: Runtime[ScoutContext] | None):
    """The long-term store and the user it is keyed by (None if the graph runs without a store)."""
    if runtime is None:
        return None, "local"
    return runtime.store, getattr(runtime.context, "user_id", None) or "local"


def _apply_currency_preference(request: HiringRequest, user_text: str, runtime: Runtime[ScoutContext]) -> list[str]:
    """Long-term memory (LangGraph Store): remember the currency the user asks for, reuse it later.

    - The user asked for a currency in this request -> use it and save it as their preference.
    - They did not, but a preference is saved from an earlier run -> use the saved one.
    - Neither -> the local currency of the market.
    The LLM proposes ``request.currency``; it is accepted only if the user's own words name it.
    """
    store, user_id = _memory(runtime)
    local = ADZUNA_COUNTRIES.get(request.country_code or "", (None, None))[1]
    asked = (request.currency or "").upper()
    if asked not in memory.CURRENCIES or not memory.currency_mentioned(user_text, asked):
        asked = ""
    saved = memory.get_preferences(store, user_id).get("currency")

    notes = []
    if asked:
        request.currency = asked
        if store is not None and saved != asked:
            memory.save_preferences(store, user_id, currency=asked)
            notes.append(f"Saved {asked} as your preferred currency for future runs.")
    elif saved:
        request.currency = saved
        if saved != local:
            notes.append(f"Pay is also shown in {saved}, the currency you asked for in an earlier run.")
    else:
        request.currency = local
    return notes


def route_after_intake(state: ScoutState) -> str:
    """Decision 1 - is the request clear? Ask first if not."""
    if state.get("pending_questions"):
        return "clarify"
    request = state.get("request")
    if request is None or request.country_code not in ADZUNA_COUNTRIES:
        return "aggregate"  # nothing we can search; explain why instead of calling the API
    return "plan_search"


# ============================================================================ 2. clarify (HITL)
def clarify(state: ScoutState) -> dict:
    """Pause the graph and show the questions. Resumes here with the user's answers.

    LangGraph re-runs this node from the top on resume, so it has no side effects before
    ``interrupt()``. The resume value may be a list (one answer per question), a dict
    {question: answer}, or a single string that answers everything.
    """
    questions = state["pending_questions"]
    answer = interrupt({"kind": "clarify", "questions": questions})

    if isinstance(answer, dict):
        answers = [str(answer.get(q, "")) for q in questions]
    elif isinstance(answer, (list, tuple)):
        answers = [str(a) for a in answer] + [""] * (len(questions) - len(answer))
    else:
        # One free-text reply: it answers every question (intake reads it in context).
        answers = [str(answer)] * len(questions)

    qa = [QA(question=q, answer=(a.strip() or "(no answer)")) for q, a in zip(questions, answers)]
    return {
        "qa_log": qa,
        "pending_questions": [],
        "clarification_rounds": state.get("clarification_rounds", 0) + 1,
    }


# ============================================================================ 3. plan
def plan_search(state: ScoutState) -> dict:
    request = state["request"]
    msg = (
        f"Role: {request.role}\nLocation: {request.location}\nCountry code: {request.country_code}\n"
        f"Seniority: {request.seniority}\nWork mode: {request.work_mode}"
    )
    try:
        plan = llm.structured(SearchPlan, [SystemMessage(prompts.PLAN_SYSTEM), HumanMessage(msg)], max_tokens=800)
    except llm.LLMError:
        plan = SearchPlan(title_variants=[request.role], where=request.location,
                          country_code=request.country_code, rationale="Default plan (LLM unavailable).")
    plan.country_code = request.country_code  # the country is decided at intake, never by the planner
    return {"search_plan": plan, "fetch_attempt": 0}


def approve_plan(state: ScoutState) -> dict:
    """Human-in-the-loop #2: the user approves the plan or edits it before any API call."""
    if state.get("auto_approve_plan"):
        return {}
    plan = state["search_plan"]
    decision = interrupt({"kind": "approve_plan", "plan": plan.model_dump()})

    if isinstance(decision, dict) and decision.get("plan"):
        try:
            edited = SearchPlan.model_validate({**plan.model_dump(), **decision["plan"]})
            edited.country_code = plan.country_code
            return {"search_plan": edited, "notes": ["The user edited the search plan before fetching."]}
        except Exception as exc:
            return {"notes": [f"The user's plan edit was invalid ({exc.__class__.__name__}); kept the original plan."]}
    return {}


# ============================================================================ 4. fetch
def fetch_agent(state: ScoutState) -> dict:
    """One tool-calling turn. The model chooses which searches (and pages) to run."""
    plan = state["search_plan"]
    turns = state.get("fetch_turns", 0)
    history = state.get("messages", [])

    if not history:
        kickoff = HumanMessage(
            f"Search plan:\n{plan.model_dump_json(indent=1)}\n"
            f"Unique postings collected so far: {len({p.id for p in state.get('raw_postings', [])})}."
        )
        history = [SystemMessage(prompts.FETCH_SYSTEM), kickoff]
        new_messages = list(history)
    else:
        new_messages = []

    try:
        ai = llm.with_tools([search_jobs], history)
    except llm.LLMError as exc:
        # Deterministic fallback: run the plan ourselves so the run still produces data.
        log.warning("Fetch agent unavailable, running the plan directly: %s", exc)
        ai = AIMessage(
            content="",
            tool_calls=[
                {"name": "search_jobs", "id": f"fallback_{turns}_{i}", "args": {
                    "what": t, "where": plan.where, "country_code": plan.country_code,
                    "max_days_old": plan.max_days_old, "page": 1}}
                for i, t in enumerate(plan.title_variants)
            ] if turns == 0 else [],
        )

    # Bound the number of API calls this turn: per-turn limit and what is left of the run budget.
    remaining = settings.adzuna_calls_per_run - len(state.get("fetch_log", []))
    allowed = max(0, min(MAX_TOOL_CALLS_PER_TURN, remaining))
    if len(ai.tool_calls) > allowed:
        ai = AIMessage(content=ai.content, tool_calls=ai.tool_calls[:allowed], id=ai.id)

    return {"messages": new_messages + [ai], "fetch_turns": turns + 1}


def route_after_fetch_agent(state: ScoutState) -> str:
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None) and state.get("fetch_turns", 0) <= MAX_FETCH_TURNS:
        return "tools"
    return "collect"


def collect(state: ScoutState) -> dict:
    """Deduplicate everything fetched so far: by API id, then by (title, company, location),
    then by (title, location, exact stated pay) for ads cross-posted under another company name."""
    unique: dict[tuple, Posting] = {}
    seen_ids: set[str] = set()
    seen_pay: set[tuple] = set()
    for p in state.get("raw_postings", []):
        if p.id in seen_ids:
            continue
        seen_ids.add(p.id)
        key = fingerprint(p)
        if key in unique:
            continue  # the same ad re-posted under a new id
        pay = pay_fingerprint(p)
        if pay is not None and pay in seen_pay:
            continue
        if pay is not None:
            seen_pay.add(pay)
        unique[key] = p
    postings = list(unique.values())

    plan = state["search_plan"]
    variants = plan.title_variants + [state["request"].role]
    relevant = sum(title_matches(p.title, variants) for p in postings)
    return {"postings": postings, "relevant_count": relevant, "fetch_turns": 0}


def route_after_collect(state: ScoutState) -> str:
    """Decision 2 - enough relevant postings? Otherwise broaden, at most twice."""
    if state.get("relevant_count", 0) >= settings.min_postings:
        return "prepare_analysis"
    if state.get("fetch_attempt", 0) >= settings.max_fetch_retries:
        return "prepare_analysis"  # retries used up: continue with what we have and say so
    return "broaden"


def broaden(state: ScoutState) -> dict:
    """Widen the search one level (titles/dates first, then location) and fetch again."""
    plan = state["search_plan"]
    attempt = state.get("fetch_attempt", 0) + 1
    msg = (
        f"Retry {attempt} of {settings.max_fetch_retries}.\nCurrent plan:\n{plan.model_dump_json(indent=1)}\n"
        f"Relevant postings found: {state.get('relevant_count', 0)} (need {settings.min_postings})."
    )
    try:
        new_plan = llm.structured(SearchPlan, [SystemMessage(prompts.BROADEN_SYSTEM), HumanMessage(msg)], max_tokens=800)
    except llm.LLMError:
        new_plan = plan.model_copy(update={"max_days_old": 60 if attempt == 1 else 90,
                                           "where": plan.where if attempt == 1 else ""})
    new_plan.country_code = plan.country_code
    note = (f"Only {state.get('relevant_count', 0)} relevant postings after attempt {attempt}; "
            f"broadened the search: {new_plan.rationale or 'wider dates/location'}")
    return {
        "search_plan": new_plan,
        "fetch_attempt": attempt,
        "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],  # fresh tool-calling context
        "notes": [note],
    }


# ============================================================================ 5. analyse (parallel)
def _to_analyse(state: ScoutState):
    plan, request = state["search_plan"], state["request"]
    return analysis.select_for_analysis(state.get("postings", []), plan.title_variants + [request.role])


def prepare_analysis(state: ScoutState) -> dict:
    """Record how many postings the analysis cap leaves out and why the fetch loop stopped."""
    _, left_out = _to_analyse(state)
    notes = []
    if state.get("relevant_count", 0) < settings.min_postings:
        notes.append(f"Continued with {state.get('relevant_count', 0)} title-relevant postings after "
                     f"{state.get('fetch_attempt', 0)} broadened retries (minimum wanted: {settings.min_postings}).")
    return {"not_analysed": left_out, "notes": notes}


def dispatch_batches(state: ScoutState):
    """Fan out: one ``Send`` per LLM batch, plus the skill-measurement branch, all in parallel.

    Each model has its own Groq rate limit, so batch i goes to model i mod N first. Skill
    measurement only calls Adzuna, so its waits overlap with the LLM batches.
    """
    postings, _ = _to_analyse(state)
    if not postings:
        return "aggregate"
    plan, request = state["search_plan"], state["request"]
    models = settings.batch_models or (None,)
    return [
        Send("analyse_batch", BatchTask(batch_id=i, postings=batch, role=request.role,
                                        location=plan.where or request.location,
                                        variants=plan.title_variants + [request.role],
                                        model=models[i % len(models)]))
        for i, batch in enumerate(analysis.make_batches(postings))
    ] + ["measure_skills"]


def analyse_batch(task: BatchTask) -> dict:
    result = analysis.analyse_batch(task["batch_id"], task["postings"], task["role"], task["location"],
                                    task["variants"], task["model"])
    return {"batch_results": [result]}


def measure_skills(state: ScoutState) -> dict:
    """Parallel branch: check candidate skills against the full text of real ads.

    Snippets are cut at ~500 characters, so counting skills in them undercounts badly. The
    planner's expected skills and the snippet skills are only candidates; the shares reported
    come from Adzuna's own full-text counts.
    """
    checks, notes = analysis.measure_skills(state["search_plan"], state.get("postings", []),
                                            state.get("fetch_log", []))
    return {"skill_checks": checks, "notes": notes}


def aggregate(state: ScoutState) -> dict:
    """Merge every batch and compute all numbers, confidence tags and the outlook (no LLM)."""
    request = state["request"]
    notes = []
    if request.country_code not in ADZUNA_COUNTRIES:
        notes.append(f"'{request.location}' could not be mapped to a country the jobs API covers "
                     f"({', '.join(sorted(ADZUNA_COUNTRIES))}), so no postings were fetched.")
    failed = [b for b in state.get("batch_results", []) if b.error]
    if failed:
        notes.append(f"{len(failed)} analysis batch(es) fell back to rules after LLM errors.")
    facts = build_facts(request, state.get("search_plan"), state.get("postings", []),
                        state.get("batch_results", []), state.get("fetch_log", []),
                        state.get("not_analysed", 0), state.get("skill_checks", []))
    return {"facts": facts, "notes": notes}


# ============================================================================ 6. brief
def write_brief(state: ScoutState, config: RunnableConfig, runtime: Runtime[ScoutContext]) -> dict:
    """LLM writes the wording; Python assembles the brief and checks every number."""
    facts = state["facts"]
    narrative = None
    warnings = list(state.get("notes", []))
    if facts.relevant:
        try:
            narrative = llm.structured(
                BriefNarrative,
                [SystemMessage(prompts.BRIEF_SYSTEM),
                 HumanMessage(facts_for_prompt(facts) + "\nWrite one insight for each fact id above.")],
                max_tokens=1800,
                model=llm.least_loaded([settings.primary_model, settings.fallback_model]),
            )
        except llm.LLMError as exc:
            warnings.append(f"The brief was written from templates because the language model failed ({str(exc)[:120]}).")

    relevant_ids = {a.id for b in state.get("batch_results", []) for a in b.postings if a.relevant}
    brief = assemble_brief(
        facts, narrative, state["raw_request"], state.get("request"), state.get("qa_log", []),
        state.get("assumptions", []), state.get("search_plan"), state.get("fetch_attempt", 0) + 1,
        state.get("fetch_log", []), [p for p in state.get("postings", []) if p.id in relevant_ids], warnings,
    )

    # Display extra: the salary band in the user's preferred currency, if it differs.
    band, wanted = brief.recommendations.salary_band, (state["request"].currency or "")
    if band and wanted and wanted != band.currency:
        rate = fx.get_rate(band.currency, wanted)
        if rate:
            add_conversion(brief, rate)
        else:
            brief.run_notes.warnings.append(f"No exchange rate was available, so pay is shown in {band.currency} only.")

    # Long-term memory: remember this run in the user's history.
    store, user_id = _memory(runtime)
    if store is not None:
        memory.record_run(store, user_id, config["configurable"]["thread_id"], {
            "request": state["raw_request"], "role": brief.role, "location": brief.location,
            "outlook": brief.hiring_outlook.rating, "relevant_postings": brief.run_notes.relevant_postings,
            "at": brief.run_notes.generated_at,
        })
    return {"brief": brief, "brief_markdown": render_markdown(brief)}
