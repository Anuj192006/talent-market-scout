"""The jobs API exposed to the model as a LangChain tool.

Design choice: the tool returns a ``Command`` that writes the full postings straight into graph
state, while the model only sees a short JSON summary. Fifty postings would cost thousands of
tokens per call; the summary costs about a hundred, which matters on an 8k tokens/minute budget.
"""

from __future__ import annotations

import json
from typing import Annotated

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from .config import settings
from .jobs_api import JobsAPIError, search_adzuna
from .matching import title_matches
from .models import FetchRecord


@tool
def search_jobs(
    what: str,
    where: str,
    country_code: str,
    state: Annotated[dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
    max_days_old: int = 30,
    page: int = 1,
    title_only: bool = True,
) -> Command:
    """Search live job postings (Adzuna). Returns how many postings came back, how many are new,
    how many exist in total, and a few sample titles.

    Args:
        what: job title or keywords, e.g. "data analyst".
        where: city or region, e.g. "Bangalore"; empty string searches the whole country.
        country_code: two-letter country code, e.g. "in", "us", "gb".
        max_days_old: only postings newer than this many days (1-90).
        page: result page, 1 for the first 50 postings, 2 for the next 50, ...
        title_only: True (default) matches `what` against job titles only, which is precise;
            False searches the full ad text, which finds more but noisier postings.
    """
    attempt = state.get("fetch_attempt", 0)
    log = state.get("fetch_log", [])
    record = FetchRecord(
        attempt=attempt, what=what, where=where, country_code=country_code,
        max_days_old=max_days_old, page=page, title_only=title_only,
    )

    def reply(payload: dict, postings: list | None = None) -> Command:
        return Command(update={
            "raw_postings": postings or [],
            "fetch_log": [record],
            "messages": [ToolMessage(json.dumps(payload), tool_call_id=tool_call_id)],
        })

    if len(log) >= settings.adzuna_calls_per_run:
        record.error = "per-run call budget used up"
        return reply({"error": "Call budget for this run is used up. Stop searching."})

    try:
        result = search_adzuna(what, where, country_code, max(1, min(max_days_old, 90)), max(1, page), title_only)
    except JobsAPIError as exc:
        record.error = f"{exc.kind}: {exc}"
        return reply({"error": str(exc), "kind": exc.kind})

    # Counts are relative to what earlier turns collected; parallel calls in the same turn
    # can overlap, which the collect node resolves with an exact dedupe afterwards.
    plan = state.get("search_plan")
    variants = plan.title_variants if plan else [what]
    previous = state.get("raw_postings", [])
    seen = {p.id for p in previous}
    new = [p for p in result.postings if p.id not in seen]
    relevant_before = len({p.id for p in previous if title_matches(p.title, variants)})
    relevant_new = sum(title_matches(p.title, variants) for p in new)

    record.returned = len(result.postings)
    record.new_unique = len(new)
    record.total_available = result.total_available
    record.from_cache = result.from_cache
    return reply(
        {
            "returned": len(result.postings),
            "new_unique": len(new),
            "new_with_matching_title": relevant_new,
            "total_available_for_query": result.total_available,
            "matching_title_so_far": relevant_before + relevant_new,
            "target": plan.target_postings if plan else None,
            "sample_titles": [p.title for p in result.postings[:5]],
        },
        result.postings,
    )
