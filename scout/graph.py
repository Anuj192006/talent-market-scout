"""Builds the LangGraph StateGraph.

    START -> intake --(clear?)--> plan_search -> approve_plan -> fetch_agent <-> tools
               ^  \\--(no)--> clarify --+                              |
               +-----------------------+                            collect
                                                                       |
                         broaden <--(too few, retries left)-----------+
                            |                                          |
                            +--> fetch_agent              (enough / retries used up)
                                                                       v
                                                                    report -> END
"""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from . import models, nodes
from .state import ScoutState
from .tools import search_jobs

# Our Pydantic models live in the state, so the checkpointer must be allowed to restore them.
SERDE = JsonPlusSerializer(
    allowed_msgpack_modules=[
        models.HiringRequest, models.IntakeAssessment, models.QA,
        models.SearchPlan, models.Posting, models.FetchRecord,
    ]
)


def default_checkpointer() -> InMemorySaver:
    return InMemorySaver(serde=SERDE)


def build_graph(checkpointer=None, store=None):
    g = StateGraph(ScoutState)

    g.add_node("intake", nodes.intake)
    g.add_node("clarify", nodes.clarify)
    g.add_node("plan_search", nodes.plan_search)
    g.add_node("approve_plan", nodes.approve_plan)
    g.add_node("fetch_agent", nodes.fetch_agent)
    g.add_node("tools", ToolNode([search_jobs]))
    g.add_node("collect", nodes.collect)
    g.add_node("broaden", nodes.broaden)
    g.add_node("report", nodes.report)

    g.add_edge(START, "intake")
    # Decision 1: clarify or skip.
    g.add_conditional_edges("intake", nodes.route_after_intake, ["clarify", "plan_search", "report"])
    g.add_edge("clarify", "intake")  # re-interpret the request with the answers
    g.add_edge("plan_search", "approve_plan")
    g.add_edge("approve_plan", "fetch_agent")
    # Tool-calling loop: the model decides the calls, ToolNode executes them.
    g.add_conditional_edges("fetch_agent", nodes.route_after_fetch_agent, ["tools", "collect"])
    g.add_edge("tools", "fetch_agent")
    # Decision 2: enough postings, or broaden and fetch again (max 2 retries).
    g.add_conditional_edges("collect", nodes.route_after_collect, ["broaden", "report"])
    g.add_edge("broaden", "fetch_agent")
    g.add_edge("report", END)

    return g.compile(checkpointer=checkpointer or default_checkpointer(), store=store)
