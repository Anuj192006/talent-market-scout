"""Builds the LangGraph StateGraph.

    START -> intake --(clear?)--> plan_search -> approve_plan -> fetch_agent <-> tools
               ^  \\--(no)--> clarify --+                              |
               +-----------------------+                            collect
                                                                       |
                         broaden <--(too few, retries left)-----------+
                            |                                          |
                            +--> fetch_agent              (enough / retries used up)
                                                                       v
                                                              prepare_analysis
                                 Send x N /            |             \\ (no postings)
                           analyse_batch (LLM, parallel)  measure_skills   |
                                                  \\           |          /
                                                         aggregate -> write_brief -> END
"""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from . import brief, facts, models, nodes, salary
from .state import ScoutContext, ScoutState
from .tools import search_jobs

# Our Pydantic models live in the state, so the checkpointer must be allowed to restore them.
SERDE = JsonPlusSerializer(
    allowed_msgpack_modules=[
        models.HiringRequest, models.IntakeAssessment, models.QA,
        models.SearchPlan, models.Posting, models.FetchRecord, models.PostingAnalysis,
        models.BatchAnalysis, models.AnalysedPosting, models.BatchResult, models.SkillCheck,
        facts.Fact, facts.SkillCount, facts.Recency, facts.OutlookSignals, facts.Outlook, facts.MarketFacts,
        salary.SalaryStats, brief.Insight, brief.ConvertedPay, brief.SalaryBand, brief.Recommendations, brief.HiringOutlook,
        brief.EvidencePosting, brief.RunNotes, brief.MarketBrief,
    ]
)


def default_checkpointer() -> InMemorySaver:
    return InMemorySaver(serde=SERDE)


def build_graph(checkpointer=None, store=None):
    """``checkpointer`` holds each run's state (short-term); ``store`` holds user preferences
    across runs (long-term, optional: without one the agent simply remembers nothing)."""
    # context_schema: per-run data that is not state (the user id that keys long-term memory).
    g = StateGraph(ScoutState, context_schema=ScoutContext)

    g.add_node("intake", nodes.intake)
    g.add_node("clarify", nodes.clarify)
    g.add_node("plan_search", nodes.plan_search)
    g.add_node("approve_plan", nodes.approve_plan)
    g.add_node("fetch_agent", nodes.fetch_agent)
    g.add_node("tools", ToolNode([search_jobs]))
    g.add_node("collect", nodes.collect)
    g.add_node("broaden", nodes.broaden)
    g.add_node("prepare_analysis", nodes.prepare_analysis)
    g.add_node("analyse_batch", nodes.analyse_batch)
    g.add_node("measure_skills", nodes.measure_skills)
    g.add_node("aggregate", nodes.aggregate)
    g.add_node("write_brief", nodes.write_brief)

    g.add_edge(START, "intake")
    # Decision 1: clarify or skip.
    g.add_conditional_edges("intake", nodes.route_after_intake, ["clarify", "plan_search", "aggregate"])
    g.add_edge("clarify", "intake")  # re-interpret the request with the answers
    g.add_edge("plan_search", "approve_plan")
    g.add_edge("approve_plan", "fetch_agent")
    # Tool-calling loop: the model decides the calls, ToolNode executes them.
    g.add_conditional_edges("fetch_agent", nodes.route_after_fetch_agent, ["tools", "collect"])
    g.add_edge("tools", "fetch_agent")
    # Decision 2: enough postings, or broaden and fetch again (max 2 retries).
    g.add_conditional_edges("collect", nodes.route_after_collect, ["broaden", "prepare_analysis"])
    g.add_edge("broaden", "fetch_agent")
    # Fan-out: LLM batches and the skill measurement run side by side; aggregate waits for all.
    g.add_conditional_edges("prepare_analysis", nodes.dispatch_batches,
                            ["analyse_batch", "measure_skills", "aggregate"])
    g.add_edge("analyse_batch", "aggregate")
    g.add_edge("measure_skills", "aggregate")
    g.add_edge("aggregate", "write_brief")
    g.add_edge("write_brief", END)

    return g.compile(checkpointer=checkpointer or default_checkpointer(), store=store)
