"""Command-line runner.

    python -m scout.cli "Data Analyst, Bangalore"
    python -m scout.cli "Engineer, Texas" --yes      # auto-approve the search plan

The graph pauses with ``interrupt()``; this loop shows the question, reads the answer and
resumes the same thread with ``Command(resume=answer)``.
"""

from __future__ import annotations

import argparse
import json
import logging
import uuid
from pathlib import Path

from langgraph.types import Command

from .graph import build_graph


def _ask_clarifications(payload: dict) -> list[str]:
    print("\nThe agent needs a little more detail:")
    answers = []
    for i, q in enumerate(payload["questions"], 1):
        answers.append(input(f"  {i}. {q}\n     > ").strip())
    return answers


def _ask_plan_approval(payload: dict) -> dict:
    plan = payload["plan"]
    print("\nProposed search plan:")
    print(f"  titles      : {', '.join(plan['title_variants'])}")
    print(f"  location    : {plan['where'] or '(whole country)'} [{plan['country_code']}]")
    print(f"  max age     : {plan['max_days_old']} days   target: {plan['target_postings']} postings")
    print(f"  rationale   : {plan['rationale']}")
    choice = input("Approve? [Y]es / [e]dit: ").strip().lower()
    if not choice.startswith("e"):
        return {"action": "approve"}
    edits: dict = {}
    titles = input("  Titles (comma separated, blank = keep): ").strip()
    if titles:
        edits["title_variants"] = [t.strip() for t in titles.split(",") if t.strip()][:4]
    where = input("  Location (blank = keep, '-' = whole country): ").strip()
    if where:
        edits["where"] = "" if where == "-" else where
    days = input("  Max age in days (blank = keep): ").strip()
    if days.isdigit():
        edits["max_days_old"] = int(days)
    return {"action": "edit", "plan": edits}


def run(request: str, auto_approve: bool = False, thread_id: str | None = None) -> dict:
    graph = build_graph()
    config = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}
    payload: object = {"raw_request": request, "auto_approve_plan": auto_approve}

    while True:
        interrupted = None
        for update in graph.stream(payload, config, stream_mode="updates"):
            for node, _ in update.items():
                if node == "__interrupt__":
                    interrupted = update["__interrupt__"][0].value
                else:
                    print(f"  [done] {node}")
        if interrupted is None:
            break
        if interrupted["kind"] == "clarify":
            payload = Command(resume=_ask_clarifications(interrupted))
        else:
            payload = Command(resume=_ask_plan_approval(interrupted))

    return graph.get_state(config).values


def save_outputs(state: dict, out_dir: Path) -> None:
    """Write the brief as JSON and Markdown, plus the questions the agent asked."""
    out_dir.mkdir(parents=True, exist_ok=True)
    brief = state.get("brief")
    if brief is not None:
        (out_dir / "brief.json").write_text(brief.model_dump_json(indent=2))
    (out_dir / "brief.md").write_text(state.get("brief_markdown", ""))
    qa = [q.model_dump() for q in state.get("qa_log", [])]
    (out_dir / "questions.json").write_text(json.dumps(qa, indent=2))
    print(f"\nSaved brief.json, brief.md and questions.json to {out_dir}/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout")
    parser.add_argument("request", help='e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--yes", action="store_true", help="auto-approve the search plan")
    parser.add_argument("--thread", help="thread id (defaults to a new one)")
    parser.add_argument("--out", type=Path, help="folder to save brief.json / brief.md / questions.json")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    state = run(args.request, auto_approve=args.yes, thread_id=args.thread)
    print("\n" + state.get("brief_markdown", "(no output)"))
    if args.out:
        save_outputs(state, args.out)


if __name__ == "__main__":
    main()
