"""End-to-end graph behaviour with a fake LLM and a fake jobs API (fully offline)."""

import uuid

import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

from langgraph.store.memory import InMemoryStore

from scout import fx, jobs_api, llm, memory, tools
from scout.config import settings
from scout.graph import build_graph
from scout.jobs_api import JobsAPIError, SearchResult
from scout.brief import BriefNarrative
from scout.state import ScoutContext
from scout.models import BatchAnalysis, HiringRequest, IntakeAssessment, Posting, PostingAnalysis, SearchPlan


def make_postings(n: int, title: str = "Data Analyst", start: int = 0) -> list[Posting]:
    return [Posting(id=str(start + i), title=title, company=f"Company {start + i}", location="Bangalore")
            for i in range(n)]


@pytest.fixture
def fake_llm(monkeypatch):
    """Intake asks once for vague requests; the planner returns one title; the fetch agent
    searches every title variant in its first turn and then stops."""
    calls = {"structured": [], "tools": 0}

    def structured(schema, messages, max_tokens=0, **kwargs):
        text = str(messages[-1].content)  # the user turn only; system prompts contain examples
        calls["structured"].append(schema.__name__)
        if schema is IntakeAssessment:
            vague = "Engineer, Texas" in text and "Answers to earlier" not in text
            return IntakeAssessment(
                request=HiringRequest(role="Software Engineer" if "Texas" in text else "Data Analyst",
                                      location="Austin" if "Texas" in text else "Bangalore",
                                      country_code="us" if "Texas" in text else "in",
                                      currency="USD" if "USD" in text else None),
                is_clear=not vague,
                questions=["Which kind of engineer?", "Which city?"] if vague else [],
            )
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Data Analyst"], where="Bangalore", country_code="in",
                              expected_skills=["SQL", "Postgres"])
        if schema is BatchAnalysis:
            refs = [line.split(" | ")[0] for line in text.splitlines() if line.startswith("p")]
            return BatchAnalysis(postings=[PostingAnalysis(ref=r, relevant=True, seniority="mid",
                                                           skills=["sql", "Postgres"]) for r in refs])
        if schema is BriefNarrative:
            raise llm.LLMError("narrative unavailable in tests")  # exercises the template path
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


@pytest.fixture(autouse=True)
def fake_skill_counts(monkeypatch):
    """Full-text skill counts: SQL in 60% of ads, everything else in 20%."""
    measured = []

    def count(title, skill, where, country_code, max_days_old):
        measured.append(skill)
        return jobs_api.SkillCount(total=300 if skill == "SQL" else 100, sample_ids=["1", "2"], from_cache=False)

    monkeypatch.setattr(jobs_api, "count_skill_mentions", count)
    return measured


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
    brief = state["brief"]
    assert brief.run_notes.relevant_postings == 60
    assert {i.id for i in brief.insights} >= {"demand", "skills_core"}
    assert brief.recommendations.lead_skills[:2] == ["SQL", "PostgreSQL"]  # "Postgres" merged; SQL most common
    sql = next(k for k in state["facts"].skills if k.name == "SQL")
    assert (sql.method, sql.postings, sql.base, sql.share) == ("full_text_count", 300, 500, 0.6)
    assert brief.hiring_outlook.rating in {"Favourable", "Competitive", "Hard to fill"}
    assert "# Talent market brief" in state["brief_markdown"]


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
    assert sum(n.startswith("Only") and "broadened the search" in n for n in state["notes"]) == 2
    assert any(n.startswith("Continued with") for n in state["notes"])  # the brief says so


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
    assert state["brief"].insights[0].confidence == "Low"


def test_more_than_200_postings_are_split_into_parallel_batches(fake_llm, monkeypatch):
    fake_search(monkeypatch, 50)

    def many_calls(tool_list, messages, max_tokens=0):  # agent asks for 5 pages at once
        if any(isinstance(m, AIMessage) and m.tool_calls for m in messages):
            return AIMessage(content="Done.")
        return AIMessage(content="", tool_calls=[{
            "name": "search_jobs", "id": f"c{i}",
            "args": {"what": "Data Analyst", "where": "Bangalore", "country_code": "in", "page": i}}
            for i in range(1, 5)])

    monkeypatch.setattr(llm, "with_tools", many_calls)
    graph, config = build_graph(), new_config()
    state, _ = run(graph, {"raw_request": "Data Analyst, Bangalore", "auto_approve_plan": True}, config)
    assert len(state["postings"]) == 200
    assert len(state["batch_results"]) == 8  # 200 / batch size 25
    assert {b.model for b in state["batch_results"]} == set(settings.batch_models)  # spread across models
    assert state["brief"].run_notes.postings_analysed == 200


def test_skill_measurement_degrades_when_api_budget_is_gone(fake_llm, monkeypatch):
    fake_search(monkeypatch, 60)

    def no_budget(*args, **kwargs):
        raise JobsAPIError("budget", "Daily cap reached")

    monkeypatch.setattr(jobs_api, "count_skill_mentions", no_budget)
    graph, config = build_graph(), new_config()
    state, _ = run(graph, {"raw_request": "Data Analyst, Bangalore", "auto_approve_plan": True}, config)
    assert len(state["skill_checks"]) == 1  # stopped after the first refusal
    assert all(k.method == "snippets" for k in state["facts"].skills)  # fell back to snippet counts
    assert any("Stopped measuring skills" in w for w in state["brief"].run_notes.warnings)


# ---------------------------------------------------------------- long-term memory (Store)
def paid_postings(monkeypatch):
    """60 Bangalore postings that state an annual salary of INR 10-14 lakh."""
    def search(what, where, country_code, max_days_old=30, page=1, title_only=True):
        ps = make_postings(60)
        for p in ps:
            p.salary_min, p.salary_max, p.salary_is_predicted = 1_000_000, 1_400_000, False
        return SearchResult(ps, 60, False)

    monkeypatch.setattr(tools, "search_adzuna", search)


def test_store_remembers_currency_across_threads_and_keeps_users_apart(fake_llm, monkeypatch):
    paid_postings(monkeypatch)
    monkeypatch.setattr(fx, "get_rate", lambda base, quote: fx.FxRate(base, quote, 0.012, "2026-12-11"))
    store = InMemoryStore()
    graph = build_graph(store=store)
    asha = ScoutContext(user_id="asha")

    first = graph.invoke({"raw_request": "Data Analyst, Bangalore, salaries in USD", "auto_approve_plan": True},
                         new_config(), context=asha)
    assert memory.get_preferences(store, "asha") == {"currency": "USD"}
    assert any("Saved USD" in a for a in first["assumptions"])

    # New thread: the checkpointer starts empty, but the Store still knows the preference.
    second = graph.invoke({"raw_request": "Data Analyst, Bangalore", "auto_approve_plan": True},
                          new_config(), context=asha)
    assert second["request"].currency == "USD"
    band = second["brief"].recommendations.salary_band
    assert band.currency == "INR" and band.median == 1_200_000  # computed in the market's currency
    assert (band.converted.currency, band.converted.median) == ("USD", 14_400)  # shown converted
    assert "In USD" in second["brief_markdown"]
    assert len(memory.recent_runs(store, "asha")) == 2

    # Another user has no preference: local currency, no conversion.
    other = graph.invoke({"raw_request": "Data Analyst, Bangalore", "auto_approve_plan": True},
                         new_config(), context=ScoutContext(user_id="ben"))
    assert other["request"].currency == "INR"
    assert other["brief"].recommendations.salary_band.converted is None


def test_currency_invented_by_the_llm_is_not_saved(fake_llm, monkeypatch):
    fake_search(monkeypatch, 60)
    real = llm.structured

    def eager(schema, messages, max_tokens=0, **kwargs):
        out = real(schema, messages, max_tokens, **kwargs)
        if schema is IntakeAssessment:
            out.request.currency = "EUR"  # the user never mentioned euros
        return out

    monkeypatch.setattr(llm, "structured", eager)
    store = InMemoryStore()
    state = build_graph(store=store).invoke({"raw_request": "Data Analyst, Bangalore", "auto_approve_plan": True},
                                            new_config(), context=ScoutContext(user_id="asha"))
    assert state["request"].currency == "INR"
    assert memory.get_preferences(store, "asha") == {}


@pytest.mark.parametrize("text,code,expected", [
    ("Data Analyst, Bangalore, salaries in USD", "USD", True),
    ("pay in ₹ please", "INR", True),
    ("Sales roles across Europe", "EUR", False),
    ("Brand Manager, Cape Town", "ZAR", False),
    ("Engineer, London, in pounds", "GBP", True),
])
def test_currency_mentioned(text, code, expected):
    assert memory.currency_mentioned(text, code) is expected


# ---------------------------------------------------------------- edge cases
def test_vague_answers_stop_after_two_rounds_of_questions(fake_llm, monkeypatch):
    fake_search(monkeypatch, 60)
    real = llm.structured

    def never_clear(schema, messages, max_tokens=0, **kwargs):
        out = real(schema, messages, max_tokens, **kwargs)
        if schema is IntakeAssessment and "may not ask any more" not in str(messages[-1].content):
            out.is_clear, out.questions = False, ["Which kind of engineer?"]
        return out

    monkeypatch.setattr(llm, "structured", never_clear)
    graph, config = build_graph(), new_config()
    _, paused = run(graph, {"raw_request": "Engineer, Texas", "auto_approve_plan": True}, config)
    _, paused = run(graph, Command(resume="not sure"), config)
    assert paused and paused[0].value["kind"] == "clarify"  # asked a second time
    state, paused = run(graph, Command(resume="whatever"), config)
    assert paused is None  # never a third pause: it assumes and finishes
    assert state["clarification_rounds"] == 2
    assert state["brief"] is not None


def test_unsupported_country_is_explained_without_calling_the_api(fake_llm, monkeypatch):
    counter = fake_search(monkeypatch, 60)
    real = llm.structured

    def lagos(schema, messages, max_tokens=0, **kwargs):
        out = real(schema, messages, max_tokens, **kwargs)
        if schema is IntakeAssessment:
            out.request = HiringRequest(role="Nurse", location="Lagos", country_code=None)
            out.is_clear, out.questions = True, []
        return out

    monkeypatch.setattr(llm, "structured", lagos)
    graph, config = build_graph(), new_config()
    state, paused = run(graph, {"raw_request": "Nurse, Lagos", "auto_approve_plan": True}, config)
    assert paused is None
    assert counter["calls"] == 0
    assert "could not be mapped" in state["brief_markdown"]
