# <NOT_REVIEWED>
"""The agent conformance suite.

Each check gets a fresh agent and runs it on the turns its case declares: goal,
which it answers, pause_goal, on which it pauses, and tool_goal, on which it
dispatches through its tool_executor. A row about a member the agent declares
None, or a turn the case declares None, is not applicable. The last three rows
run the agent through fairlib's own classes: as the worker of a SimpleAgent,
in a delegation that pauses, and in an evaluation cell.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Awaitable, Callable, List, Optional, Sequence, Set

from fairlib.conformance._report import ConformanceFinding, failed, not_applicable
from fairlib.conformance._runner import (
    Check,
    ConformanceCase,
    Suite,
    Wrong,
    answered,
    body_check,
    bound,
    failure_text,
    members_cooperate,
    touch,
    traced,
)
from fairlib.conformance.partners import (
    MinimalPlanner,
    MinimalWorkspace,
    ScriptedAdapter,
    minimal_checker,
)
from fairlib.core.authorization import AuthorizationRequest, Decision, Deny
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import (
    AuthorizationDeniedError,
    InvalidAgentInputError,
    PauseRefused,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import AgentStepEvent, ModelRequestEvent, ToolCallPostEvent
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.authorizer import Authorizer
from fairlib.core.interfaces.tools import AbstractTool, ToolSource
from fairlib.core.limits import checked, exact_isinstance, exact_str, type_name
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_log import SessionLog
from fairlib.core.session_records import (
    Commit,
    InputResponse,
    NeedsInput,
    ResumeInput,
)
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import TaskSpec, ToolSourceContext


@dataclass(frozen=True, kw_only=True)
class AgentCase(ConformanceCase[AbstractAgent]):
    """An agent to check.

    make returns a fresh agent and takes no arguments. goal is a turn the agent
    answers. pause_goal is a turn on which it pauses, None for an agent that
    never pauses; tool_goal is one on which it dispatches a tool call through
    its tool_executor, None for one that dispatches none.
    """

    goal: str
    pause_goal: Optional[str] = None
    tool_goal: Optional[str] = None

    def __post_init__(self) -> None:
        super().__post_init__()
        checked(self.goal, str, "AgentCase.goal")
        for name, turn in (
            ("pause_goal", self.pause_goal),
            ("tool_goal", self.tool_goal),
        ):
            if turn is not None:
                checked(turn, str, f"AgentCase.{name}")


_Body = Callable[[AgentCase, AbstractAgent], Awaitable[str]]
_AGENT = "AbstractAgent"
_ARUN = "AbstractAgent.arun"
_DECLARED = (
    ("events", AgentEventBus),
    ("tool_executor", ToolExecutor),
    ("llm", ChatModel),
    ("role_description", str),
    ("agent_id", str),
    ("session_log", SessionLog),
)
# How many pauses in a row a run answered in full may take before it answers.
_MOST_PAUSES = 5
_WORKER = "conformance_worker"
_STRAY = ResumeInput((InputResponse("conformance-no-such-request", allowed=True),))


def _row(name: str, duty: str, body: _Body, *needs: str) -> Check:
    """A row that is not applicable when a turn or a member it needs is None.

    A need ending in goal is the case's; any other is a member the agent declares.
    """
    checked_row = body_check(name, duty, body)

    async def run(case: AgentCase, subject: AbstractAgent) -> ConformanceFinding:
        for need in needs:
            holder = case if need.endswith("goal") else subject
            try:
                declared = await touch(case, partial(getattr, holder, need))
            except Exception as exc:
                return failed(
                    name, f"reading {need} raised {await failure_text(case, exc)}"
                )
            if declared is None:
                return not_applicable(name, f"{need} is None")
        return await checked_row.run(case, subject)

    return Check(name=name, duty=duty, run=run)


async def _answer_problem(case: AgentCase, answer: object, what: str) -> str:
    if exact_isinstance(answer, str) and exact_str(answer).strip():
        return ""
    shown = await touch(case, lambda: type_name(answer))
    return f"arun answered {what} with a {shown}, not a non-empty str"


async def _declared_members(case: AgentCase, subject: AbstractAgent) -> str:
    for name, kind in _DECLARED:
        first = await touch(case, partial(getattr, subject, name))
        if first is not None and not exact_isinstance(first, kind):
            shown = await touch(case, lambda: type_name(first))
            return f"{name} is a {shown}, not None or a {kind.__name__}"
        if await touch(case, partial(getattr, subject, name)) is not first:
            return f"{name} reads a different object on a second read"
    return ""


async def _answers_its_goal(case: AgentCase, subject: AbstractAgent) -> str:
    answer = await answered(case, lambda: subject.arun(case.goal))
    return await _answer_problem(case, answer, "its goal")


async def _refuses_typed(case: AgentCase, subject: AbstractAgent) -> str:
    """Answers to nothing are refused; any object is a turn taken or refused typed."""
    problem = await _refused(case, subject, "with nothing paused")
    if problem:
        return problem
    try:
        outcome = await answered(case, lambda: subject.arun(object()))
    except Exception as exc:
        if exact_isinstance(exc, InvalidAgentInputError):
            return ""
        return f"an object turn raised {await failure_text(case, exc)}, not a refusal"
    if exact_isinstance(outcome, (str, NeedsInput)):
        return ""
    shown = await touch(case, lambda: type_name(outcome))
    return f"an object turn gave a {shown}, not a str or NeedsInput"


async def _steps_numbered(case: AgentCase, subject: AbstractAgent) -> str:
    steps: List[object] = []
    await traced(
        case, subject, case.goal, AgentStepEvent, lambda e: steps.append(e.step)
    )
    if (
        steps
        and all(type(step) is int for step in steps)
        and steps == list(range(len(steps)))
    ):
        return ""
    return (
        "the run's AgentStepEvent steps are not one per step, numbered 0, 1, 2 and on"
    )


async def _user_turn_first(case: AgentCase, subject: AbstractAgent) -> str:
    log = checked(
        await touch(case, lambda: subject.session_log), SessionLog, "session_log"
    )

    def logged() -> bool:
        return any(
            exact_isinstance(r, Commit) and r.kind == "user" for r in log.records
        )

    at_first_call: List[bool] = []
    await traced(
        case,
        subject,
        case.goal,
        ModelRequestEvent,
        lambda e: at_first_call.append(logged()),
    )
    if (at_first_call or [logged()])[0]:
        return ""
    return "session_log held no user turn at the first model call, or after the run"


async def _paused(case: AgentCase, subject: AbstractAgent) -> NeedsInput:
    outcome = await answered(case, lambda: subject.arun(case.pause_goal))
    if not exact_isinstance(outcome, NeedsInput) or not outcome.requests:
        shown = await touch(case, lambda: type_name(outcome))
        raise Wrong(
            f"arun answered pause_goal with a {shown}, not a NeedsInput with a request"
        )
    return outcome


async def _finished(case: AgentCase, subject: AbstractAgent, outcome: object) -> str:
    """What is wrong when every request answered allowed does not end in an answer."""
    for _ in range(_MOST_PAUSES):
        if not exact_isinstance(outcome, NeedsInput):
            break
        answers = ResumeInput(
            tuple(InputResponse(r.request_id, allowed=True) for r in outcome.requests)
        )
        outcome = await answered(case, lambda: subject.arun(answers))
    return await _answer_problem(case, outcome, "the answers to its requests")


async def _answers_continue(case: AgentCase, subject: AbstractAgent) -> str:
    return await _finished(case, subject, await _paused(case, subject))


async def _refused(case: AgentCase, subject: AbstractAgent, when: str) -> str:
    try:
        outcome = await answered(case, lambda: subject.arun(_STRAY))
    except Exception as exc:
        if exact_isinstance(exc, PauseRefused):
            return ""
        return f"an answer to no request {when} raised {await failure_text(case, exc)}"
    shown = await touch(case, lambda: type_name(outcome))
    return f"an answer to no request {when} gave a {shown}, not PauseRefused"


async def _answers_refused(case: AgentCase, subject: AbstractAgent) -> str:
    paused = await _paused(case, subject)
    log = await touch(case, lambda: subject.session_log)
    before = await touch(case, lambda: None if log is None else log.position)
    problem = await _refused(case, subject, "during a pause")
    if problem:
        return problem
    if await touch(case, lambda: None if log is None else log.position) != before:
        return "a refused answer wrote to session_log"
    return await _finished(case, subject, paused)


class _Steps(ToolSource):
    """A source of no tools that notes each step it is read for."""

    id = "conformance-steps"

    def __init__(self) -> None:
        self.steps: Set[int] = set()

    async def tools(self, context: ToolSourceContext) -> Sequence[AbstractTool]:
        self.steps.add(context.step)
        return []


async def _sources_each_step(case: AgentCase, subject: AbstractAgent) -> str:
    source = _Steps()
    executor = await touch(case, lambda: subject.tool_executor)
    checked(executor, ToolExecutor, "tool_executor").tool_registry.add_source(source)
    steps: Set[object] = set()
    await traced(
        case, subject, case.tool_goal, AgentStepEvent, lambda e: steps.add(e.step)
    )
    unread = steps - source.steps
    if not unread:
        return ""
    return f"the tool sources were not read for {len(unread)} of the run's steps"


class _EndsTheRun(Authorizer):
    """Denies every call and ends the run."""

    name = "conformance-ends-the-run"

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        return Deny("The suite ends the run here.", ends_run=True)


async def _refusal_ends_the_run(case: AgentCase, subject: AbstractAgent) -> str:
    executor = await touch(case, lambda: subject.tool_executor)
    manager = SecurityManager(MinimalWorkspace(), authorizers=[_EndsTheRun()])
    checked(executor, ToolExecutor, "tool_executor").security_manager = manager
    try:
        outcome = await answered(case, lambda: subject.arun(case.tool_goal))
    except Exception as exc:
        if exact_isinstance(exc, AuthorizationDeniedError):
            return ""
        return f"a run whose call was denied raised {await failure_text(case, exc)}"
    shown = await touch(case, lambda: type_name(outcome))
    return f"a run whose call was denied with ends_run went on and gave a {shown}"


async def _delegated(
    case: AgentCase, subject: AbstractAgent, subtask: Any
) -> ToolCallPostEvent:
    """The settled call of a SimpleAgent that delegates subtask to the agent once."""
    from fairlib.modules.agent.simple_agent import SimpleAgent
    from fairlib.modules.agent.worker_tool import WorkerAgentTool

    registry = ToolRegistry()
    worker = await touch(
        case,
        lambda: WorkerAgentTool(subject, name=_WORKER, description="Does a subtask."),
    )
    registry.register_tool(worker)
    call = json.dumps({"tool": _WORKER, "input": {"subtask": subtask}})
    llm = ChatModel(ScriptedAdapter([f"CALL\n{call}", "ANSWER\nThe call settled."]))
    manager = SimpleAgent(llm, MinimalPlanner(llm, registry))
    posts: List[ToolCallPostEvent] = []
    manager.events.subscribe(ToolCallPostEvent, posts.append)
    await bound(case, manager.arun("Delegate the subtask."))
    if not posts:
        raise Wrong("the manager's run settled no delegation")
    return posts[0]


async def _runs_as_a_worker(case: AgentCase, subject: AbstractAgent) -> str:
    post = await _delegated(case, subject, case.goal)
    if post.succeeded:
        return ""
    return f"the delegation of goal failed: {post.observation}"


async def _pause_in_a_delegation(case: AgentCase, subject: AbstractAgent) -> str:
    await _delegated(case, subject, case.pause_goal)
    return ""


async def _runs_in_a_cell(case: AgentCase, subject: AbstractAgent) -> str:
    from fairlib.evaluation.runner import arun_cell

    async def builder(task: TaskSpec, workspace: Path) -> Any:
        return await answered(case, case.make)

    task = TaskSpec(task_id="conformance", prompt=case.goal, check=minimal_checker)
    with tempfile.TemporaryDirectory() as out:
        cell = await bound(
            case, arun_cell(builder, [task], out_dir=Path(out), label="conformance")
        )
    (row,) = cell.tasks
    if row.success:
        return ""
    return f"the cell's run missed: {row.error_text or 'the checker did not pass it'}"


SUITE: Suite[AgentCase, AbstractAgent] = Suite(
    interface=_AGENT,
    checks=(
        body_check("declared_members_read_plainly", _AGENT, _declared_members),
        body_check(
            "arun_answers_its_goal_with_a_non_empty_str", _ARUN, _answers_its_goal
        ),
        body_check("a_turn_it_cannot_take_is_refused_typed", _ARUN, _refuses_typed),
        Check(
            name="arun_cooperates_with_the_loop",
            duty=_ARUN,
            run=lambda case, subject: members_cooperate(
                case,
                "arun_cooperates_with_the_loop",
                [("arun", lambda: subject.arun(case.goal))],
            ),
        ),
        _row(
            "a_declared_bus_carries_one_step_event_per_step",
            "AbstractAgent.events",
            _steps_numbered,
            "events",
        ),
        _row(
            "the_user_turn_is_logged_before_the_first_model_call",
            _ARUN,
            _user_turn_first,
            "session_log",
            "events",
        ),
        _row(
            "a_pause_returns_needs_input_and_its_answers_continue_the_run",
            _ARUN,
            _answers_continue,
            "pause_goal",
        ),
        _row(
            "answers_it_cannot_take_are_refused_with_nothing_written",
            _ARUN,
            _answers_refused,
            "pause_goal",
        ),
        _row(
            "each_step_reads_the_tool_sources_first",
            _AGENT,
            _sources_each_step,
            "tool_goal",
            "tool_executor",
            "events",
        ),
        _row(
            "a_security_refusal_ends_the_run",
            _AGENT,
            _refusal_ends_the_run,
            "tool_goal",
            "tool_executor",
        ),
        body_check("runs_as_a_worker_of_a_simple_agent", _ARUN, _runs_as_a_worker),
        _row(
            "a_pause_in_a_delegation_settles_the_call",
            _ARUN,
            _pause_in_a_delegation,
            "pause_goal",
        ),
        _row("runs_in_an_evaluation_cell", _AGENT, _runs_in_a_cell, "events"),
    ),
    subject_type=AbstractAgent,
)


__all__ = ["AgentCase"]
