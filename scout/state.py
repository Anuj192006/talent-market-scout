"""The graph state: one typed dictionary that every node reads from and writes to.

Fields with ``Annotated[..., reducer]`` are *accumulated* across nodes (and across parallel
branches); every other field is simply overwritten by the last node that returns it.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from .brief import MarketBrief
from .facts import MarketFacts
from .models import QA, BatchResult, FetchRecord, HiringRequest, Posting, SearchPlan, SkillCheck


class ScoutState(TypedDict, total=False):
    # ---- input ------------------------------------------------------------------
    raw_request: str  # the hiring request exactly as the user typed it
    auto_approve_plan: bool  # skip the plan-approval pause (CLI flag / tests)

    # ---- intake & clarification (human-in-the-loop #1) -------------------------------
    request: Optional[HiringRequest]  # current interpretation of the request
    pending_questions: list[str]  # questions to show at the next pause (empty = clear)
    clarification_rounds: int  # how many times we have paused to ask (max 2)
    qa_log: Annotated[list[QA], operator.add]  # every question asked + answer given
    assumptions: list[str]  # interpretations made without asking (owned by intake)

    # ---- search plan (human-in-the-loop #2) -----------------------------------------
    search_plan: Optional[SearchPlan]  # what to search for; the user may edit it

    # ---- fetching ---------------------------------------------------------------------
    messages: Annotated[list[AnyMessage], add_messages]  # fetch agent's tool-calling scratchpad
    fetch_attempt: int  # 0 = first search, 1-2 = broadened retries
    fetch_turns: int  # tool-calling turns in the current attempt (bounded)
    raw_postings: Annotated[list[Posting], operator.add]  # everything any tool call returned
    fetch_log: Annotated[list[FetchRecord], operator.add]  # audit trail of every API call
    postings: list[Posting]  # deduplicated postings (rebuilt after each fetch)
    relevant_count: int  # postings whose title matches the plan; drives "enough postings?"

    # ---- analysis (parallel batches via Send) -----------------------------------------
    not_analysed: int  # fetched postings left out by the analysis cap
    batch_results: Annotated[list[BatchResult], operator.add]  # merged from all parallel branches
    skill_checks: list[SkillCheck]  # candidate skills counted in the full text of real ads
    facts: Optional[MarketFacts]  # every number, confidence tag and the outlook (pure Python)

    # ---- output -----------------------------------------------------------------------
    notes: Annotated[list[str], operator.add]  # warnings and decisions for the run notes
    brief: Optional[MarketBrief]  # the structured brief (JSON)
    brief_markdown: str  # the same brief rendered for people


class BatchTask(TypedDict):
    """Input of one parallel analysis branch (sent with the Send API, not the full state)."""

    batch_id: int
    postings: list[Posting]
    role: str
    location: str
    variants: list[str]
    model: Optional[str]


@dataclass
class ScoutContext:
    """Per-run context (not state): who is running the agent. Nodes read it via ``runtime.context``;
    it keys the long-term memory in the Store, so preferences follow the user across threads."""

    user_id: str = "local"
