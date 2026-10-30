# <REVIEWED_APPROVED>
"""
Helpers the two committee autograder demos share.

Overview:
    create_agent builds one committee seat, a stateless SimpleAgent over its
    tools. CaseClerk files each review a seat returns into the case folder
    and keeps the grade, both taken from the typed output a
    ToolCallPostEvent carries. watch_seat and show_schedule print what a
    seat and the manager's scheduler do, assistant_turn writes one turn of
    the manager's prompt examples, and format_report and score_line render
    a grade as text.

Used by:
    - demos/autograders/demo_committee_of_agents_coding_autograder.py
    - demos/autograders/demo_committee_of_agents_essay_autograder.py
    They run as scripts, so this folder is on the import path and they
    import it as autograder_common.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from fairlib import (
    AbstractChatModel,
    AbstractSecurityManager,
    AbstractTool,
    AgentEventBus,
    FinalGrade,
    GradeResult,
    LoopGuardTrippedEvent,
    PlannerParseErrorEvent,
    ReActPlanner,
    RoleDefinition,
    SimpleAgent,
    ToolBatchScheduledEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
    ToolExecutor,
    ToolRegistry,
    WorkerSummaryResult,
    WorkingMemory,
)


def create_agent(
    llm: AbstractChatModel,
    role_description: str,
    tools: List[AbstractTool],
    events: AgentEventBus,
    *,
    security_manager: Optional[AbstractSecurityManager] = None,
) -> SimpleAgent:
    """Build one committee seat: a stateless SimpleAgent over the given tools.

    The seat is stateless, so every delegation is planned fresh instead of
    against the history of the previous submissions' reviews.

    Args:
        security_manager: The manager the executor binds for every dispatch.
            A tool that runs code, such as CodeExecutionTool, needs one that
            reaches IsolationLevel.ISOLATED.
    """
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(role_description)
    executor = ToolExecutor(registry, security_manager, events=events)
    return SimpleAgent(
        llm,
        planner,
        WorkingMemory(),
        tool_executor=executor,
        stateless=True,
        events=events,
    )


def assistant_turn(thought: str, *actions: Tuple[str, Dict[str, object]]) -> str:
    """One manager turn of a prompt example: its thought and its tool calls.

    Each action is a tool name and its input. The turn is written with
    json.dumps, so an example is always the JSON the planner expects.
    """
    calls = [{"tool_name": name, "tool_input": args} for name, args in actions]
    return "Assistant: " + json.dumps({"thought": thought, "actions": calls})


def watch_seat(bus: AgentEventBus, seat: str) -> AgentEventBus:
    """Print one seat's tool calls, parse errors and loop-guard trips, labelled."""

    def _pre(event: ToolCallPreEvent) -> None:
        print(f"[{seat}] call {event.tool_name}: {event.tool_input}")

    def _post(event: ToolCallPostEvent) -> None:
        status = "ok" if event.succeeded else "FAILED"
        print(f"[{seat}] {event.tool_name} {status}:\n{event.observation}")

    def _parse_error(event: PlannerParseErrorEvent) -> None:
        raw = event.raw_output or ""
        print(
            f"[{seat}] planner parse error (attempt {event.attempt}, "
            f"retry={event.will_retry}, truncated={event.truncated}, "
            f"{len(raw)} chars):\n{raw}"
        )

    def _guard(event: LoopGuardTrippedEvent) -> None:
        print(
            f"[{seat}] loop guard: a repeated call at step {event.step} "
            f"(count {event.count}, threshold {event.threshold})"
        )

    bus.subscribe(ToolCallPreEvent, _pre)
    bus.subscribe(ToolCallPostEvent, _post)
    bus.subscribe(PlannerParseErrorEvent, _parse_error)
    bus.subscribe(LoopGuardTrippedEvent, _guard)
    return bus


def show_schedule(event: ToolBatchScheduledEvent) -> None:
    """Show how the executor grouped the manager's calls of one turn."""
    print(f"[scheduler] {event.batch_size} call(s) in this turn:")
    for i, group in enumerate(event.groups, start=1):
        how = "PARALLEL" if group.parallel else "sequential"
        print(
            f"  group {i}: {how:11} [{group.side_effect.value}] "
            f"{', '.join(group.tool_names)}"
        )


class CaseClerk:
    """Files what the committee returns into one case folder, off the event bus.

    Each review a seat returns is saved as a file of the case folder, named
    for the seat, so the grading tool reads it by path; the grading tool's
    typed result is kept as the grade. Both are read from the typed output
    each ToolCallPostEvent carries, never parsed out of the text the model
    read.
    """

    def __init__(self, case: Path, review_files: Dict[str, str]) -> None:
        self.case = case
        self.review_files = review_files
        self.grade: Optional[FinalGrade] = None

    def save(self, relative: str, text: str) -> None:
        """Write text to a file of the case folder and say so."""
        path = self.case / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"[case folder] filed {relative}")

    def file_result(self, event: ToolCallPostEvent) -> None:
        """Save a returned review under its seat's file, or keep a returned grade."""
        if isinstance(event.output, WorkerSummaryResult):
            if event.tool_name in self.review_files:
                self.save(self.review_files[event.tool_name], event.output.summary)
        elif isinstance(event.output, GradeResult):
            self.grade = event.output.grade


def score_line(grade: Optional[FinalGrade]) -> str:
    """The grade's final score out of the rubric's total, or a no-grade line."""
    if grade is None:
        return "NO GRADE, see the report"
    out_of = sum(item.max_score for item in grade.graded_criteria)
    return f"FINAL SCORE: {grade.final_score} / {out_of}"


def format_report(name: str, grade: Optional[FinalGrade], final_answer: str) -> str:
    """Render the committee's grade as a plain-text report.

    grade is the grading tool's result. With none, the report says so and
    shows the manager's final answer, which says why.
    """
    # The file name is collapsed to one line so it cannot break the frame.
    name = " ".join(name.split())
    lines = [f"GRADE REPORT FOR: {name}", "=" * 40, score_line(grade), ""]
    if grade is None:
        lines += [
            "The grading tool returned no grade. The manager's answer:",
            final_answer,
        ]
        return "\n".join(lines)
    lines += [
        "Overall feedback:",
        grade.overall_feedback.strip(),
        "",
        "Rubric breakdown:",
    ]
    for item in grade.graded_criteria:
        lines.append(
            f"- {item.criterion} ({item.score}/{item.max_score}): "
            f"{item.justification.strip()}"
        )
    return "\n".join(lines)
