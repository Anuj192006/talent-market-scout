"""Graph nodes (functions of state -> partial state update) and the routing functions."""

from __future__ import annotations

import logging

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import interrupt

from . import llm, prompts
from .config import settings
from .matching import fingerprint, title_matches
from .models import ADZUNA_COUNTRIES, QA, HiringRequest, IntakeAssessment, Posting, SearchPlan
from .state import ScoutState
from .tools import search_jobs

log = logging.getLogger(__name__)

MAX_TOOL_CALLS_PER_TURN = 4
MAX_FETCH_TURNS = 4


# ============================================================================ 1. intake
def intake(state: ScoutState) -> dict:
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
    if request.currency is None and request.country_code in ADZUNA_COUNTRIES:
        request.currency = ADZUNA_COUNTRIES[request.country_code][1]

    return {"request": request, "pending_questions": questions, "assumptions": result.assumptions}


def route_after_intake(state: ScoutState) -> str:
    """Decision 1 - is the request clear? Ask first if not."""
    if state.get("pending_questions"):
        return "clarify"
    request = state.get("request")
    if request is None or request.country_code not in ADZUNA_COUNTRIES:
        return "report"  # nothing we can search; explain why instead of calling the API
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
    """Deduplicate everything fetched so far: by API id, then by (title, company, location)."""
    unique: dict[tuple, Posting] = {}
    seen_ids: set[str] = set()
    for p in state.get("raw_postings", []):
        if p.id in seen_ids:
            continue
        seen_ids.add(p.id)
        unique.setdefault(fingerprint(p), p)  # the same ad re-posted under a new id
    postings = list(unique.values())

    plan = state["search_plan"]
    variants = plan.title_variants + [state["request"].role]
    relevant = sum(title_matches(p.title, variants) for p in postings)
    return {"postings": postings, "relevant_count": relevant, "fetch_turns": 0}


def route_after_collect(state: ScoutState) -> str:
    """Decision 2 - enough relevant postings? Otherwise broaden, at most twice."""
    if state.get("relevant_count", 0) >= settings.min_postings:
        return "report"
    if state.get("fetch_attempt", 0) >= settings.max_fetch_retries:
        return "report"  # retries used up: continue with what we have and say so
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


# ============================================================================ 5. report (Day 1 stub)
def report(state: ScoutState) -> dict:
    """Temporary end of the graph: summarise what was fetched. Replaced by analysis + brief."""
    request = state.get("request")
    postings = state.get("postings", [])
    lines = [f"# Fetch summary: {request.role if request else '?'} - {request.location if request else '?'}", ""]
    if request is None or request.country_code not in ADZUNA_COUNTRIES:
        lines.append("The location could not be mapped to a country the jobs database covers.")
    lines.append(f"- Unique postings: {len(postings)}; title-relevant: {state.get('relevant_count', 0)}")
    lines.append(f"- API calls: {len(state.get('fetch_log', []))}; fetch attempts: {state.get('fetch_attempt', 0) + 1}")
    for n in state.get("notes", []):
        lines.append(f"- Note: {n}")
    return {"brief_markdown": "\n".join(lines)}
