"""End-to-end graph behaviour with a fake LLM and a fake jobs API (fully offline)."""

import uuid

import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

from scout import llm, tools
from scout.graph import build_graph
from scout.jobs_api import JobsAPIError, SearchResult
from scout.models import HiringRequest, IntakeAssessment, Posting, SearchPlan


def make_postings(n: int, title: str = "Data Analyst", start: int = 0) -> list[Posting]:
    return [Posting(id=str(start + i), title=title, company=f"Company {start + i}", location="Bangalore")
            for i in range(n)]


@pytest.fixture
def fake_llm(monkeypatch):
    """Intake asks once for vague requests; the planner returns one title; the fetch agent
    searches every title variant in its first turn and then stops."""
    calls = {"structured": [], "tools": 0}

    def structured(schema, messages, max_tokens=0):
        text = str(messages[-1].content)  # the user turn only; system prompts contain examples
        calls["structured"].append(schema.__name__)
        if schema is IntakeAssessment:
            vague = "Engineer, Texas" in text and "Answers to earlier" not in text
            return IntakeAssessment(
                request=HiringRequest(role="Software Engineer" if "Texas" in text else "Data Analyst",
                                      location="Austin" if "Texas" in text else "Bangalore",
                                      country_code="us" if "Texas" in text else "in"),
                is_clear=not vague,
                questions=["Which kind of engineer?", "Which city?"] if vague else [],
            )
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Data Analyst"], where="Bangalore", country_code="in")
        raise AssertionError(schema)

    def with_tools(tool_list, messages, max_tokens=0):
        calls["tools"] += 1
        if any(isinstance(m, AIMessage) and m.tool_calls for m in messages):
            return AIMessage(content="Done.")
        return AIMessage(content="", tool_calls=[{
            "name": "search_jobs", "id": f"call_{calls['tools']}",
            "args": {"what": "Data Analyst", "where": "Bangalore", "country_code": "in"}}])

    monkeypatch.setattr(llm, "structured", structured)
    monkeypatch.setattr(llm, "with_tools", with_tools)
    return calls


def fake_search(monkeypatch, n_per_call: int):
    counter = {"calls": 0}

    def search(what, where, country_code, max_days_old=30, page=1, title_only=True):
        counter["calls"] += 1
        return SearchResult(make_postings(n_per_call, start=counter["calls"] * 1000), 500, False)

    monkeypatch.setattr(tools, "search_adzuna", search)
    return counter


def run(graph, payload, config):
    result = graph.invoke(payload, config)
    return result, result.get("__interrupt__")


def new_config():
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def test_clear_request_goes_straight_through(fake_llm, monkeypatch):
    fake_search(monkeypatch, 60)
    graph, config = build_graph(), new_config()
    state, paused = run(graph, {"raw_request": "Data Analyst, Bangalore", "auto_approve_plan": True}, config)
    assert paused is None
    assert state["qa_log"] == []
    assert state["relevant_count"] == 60
    assert state["fetch_attempt"] == 0


def test_ambiguous_request_pauses_and_resumes_on_same_thread(fake_llm, monkeypatch):
    fake_search(monkeypatch, 60)
    graph, config = build_graph(), new_config()
    _, paused = run(graph, {"raw_request": "Engineer, Texas", "auto_approve_plan": True}, config)
    assert paused and paused[0].value["kind"] == "clarify"
    assert len(paused[0].value["questions"]) == 2

    state, paused = run(graph, Command(resume=["Software", "Austin"]), config)
    assert paused is None
    assert [qa.answer for qa in state["qa_log"]] == ["Software", "Austin"]
    assert state["request"].location == "Austin"
    assert state["clarification_rounds"] == 1


def test_too_few_postings_broadens_at_most_twice(fake_llm, monkeypatch):
    counter = fake_search(monkeypatch, 3)  # always far below the minimum
    graph, config = build_graph(), new_config()
    state, paused = run(graph, {"raw_request": "Data Analyst, Bangalore", "auto_approve_plan": True}, config)
    assert paused is None
    assert state["fetch_attempt"] == 2  # two broadened retries, then stop
    assert counter["calls"] == 3  # one fetch per attempt with this fake agent
    assert sum("broadened" in n for n in state["notes"]) == 2


def test_plan_approval_pause_accepts_edits(fake_llm, monkeypatch):
    fake_search(monkeypatch, 60)
    graph, config = build_graph(), new_config()
    _, paused = run(graph, {"raw_request": "Data Analyst, Bangalore"}, config)
    assert paused[0].value["kind"] == "approve_plan"
    state, _ = run(graph, Command(resume={"action": "edit", "plan": {"max_days_old": 14}}), config)
    assert state["search_plan"].max_days_old == 14
    assert state["search_plan"].country_code == "in"  # the user cannot move the country by accident


def test_jobs_api_errors_do_not_crash_the_run(fake_llm, monkeypatch):
    def failing(*args, **kwargs):
        raise JobsAPIError("rate_limited", "Adzuna rate limit hit.")

    monkeypatch.setattr(tools, "search_adzuna", failing)
    graph, config = build_graph(), new_config()
    state, paused = run(graph, {"raw_request": "Data Analyst, Bangalore", "auto_approve_plan": True}, config)
    assert paused is None
    assert state["postings"] == []
    assert all(r.error and r.error.startswith("rate_limited") for r in state["fetch_log"])


def test_llm_outage_falls_back_to_literal_request_and_plan_driven_fetch(monkeypatch):
    def down(*args, **kwargs):
        raise llm.LLMError("provider down")

    monkeypatch.setattr(llm, "structured", down)
    monkeypatch.setattr(llm, "with_tools", down)
    fake_search(monkeypatch, 60)
    graph, config = build_graph(), new_config()
    state, paused = run(graph, {"raw_request": "Data Analyst, Bangalore", "auto_approve_plan": True}, config)
    # Without an LLM the country cannot be inferred, so the agent explains instead of guessing.
    assert paused is None
    assert state["request"].role == "Data Analyst"
    assert "could not be mapped" in state["brief_markdown"]
