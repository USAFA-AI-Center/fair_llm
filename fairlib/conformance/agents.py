# <NOT_REVIEWED>
# fairlib/conformance/agents.py
"""The agent conformance suite.

Each check gets a fresh agent and runs it on the turns its case declares: goal,
which it answers, pause_goal, on which it pauses, and tool_goal, on which it
dispatches through its tool_executor. A row about a member the agent declares
None, or a turn the case declares None, is not applicable. The last four rows
run the agent through fairlib's own classes: in a delegation that pauses, in
an evaluation cell, as the job of a JobRunner, and last as the worker of a
SimpleAgent.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Awaitable, Callable, List, Optional, Sequence, Set, cast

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
    quoted,
    touch,
    traced,
)
from fairlib.conformance._with_partners import (
    MOST_PAUSES,
    as_a_job,
    delegated,
    in_a_cell,
    partners_row,
)
from fairlib.conformance.partners import MinimalWorkspace, minimal_checker
from fairlib.core.authorization import AuthorizationRequest, Decision, Deny
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import (
    AuthorizationDeniedError,
    InvalidAgentInputError,
    PauseRefused,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import AgentStepEvent, ModelRequestEvent
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.authorizer import Authorizer
from fairlib.core.interfaces.tool_source import ToolSource
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.limits import checked, exact_isinstance, exact_str, type_name
from fairlib.core.message import Message
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_log import SessionLog
from fairlib.core.session_records import (
    Commit,
    InputResponse,
    NeedsInput,
    ResumeInput,
)
from fairlib.core.tool_executor import ToolExecutor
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


async def _answer(case: AgentCase, answer: object, what: str) -> str:
    """How arun answered what; Wrong unless it is a non-empty str."""
    if exact_isinstance(answer, str) and exact_str(answer).strip():
        return f"arun answered {what} with {quoted(exact_str(answer))}"
    shown = await touch(case, lambda: type_name(answer))
    raise Wrong(f"arun answered {what} with a {shown}, not a non-empty str")


async def _declared_members(case: AgentCase, subject: AbstractAgent) -> str:
    for name, kind in _DECLARED:
        first = await touch(case, partial(getattr, subject, name))
        if first is not None and not exact_isinstance(first, kind):
            shown = await touch(case, lambda: type_name(first))
            raise Wrong(f"{name} is a {shown}, not None or a {kind.__name__}")
        if await touch(case, partial(getattr, subject, name)) is not first:
            raise Wrong(f"{name} reads a different object on a second read")
    names = ", ".join(name for name, _ in _DECLARED)
    return f"{names} each read None or its type, the same object twice"


async def _answers_its_goal(case: AgentCase, subject: AbstractAgent) -> str:
    answer = await answered(case, lambda: subject.arun(case.goal))
    return await _answer(case, answer, "its goal")


async def _refuses_typed(case: AgentCase, subject: AbstractAgent) -> str:
    """Answers to nothing are refused; any object is a turn taken or refused typed."""
    refused = await _refused(case, subject, "with nothing paused")
    try:
        outcome = await answered(case, lambda: subject.arun(object()))
    except Exception as exc:
        if exact_isinstance(exc, InvalidAgentInputError):
            return f"{refused}, and an object turn raised InvalidAgentInputError"
        raise Wrong(
            f"an object turn raised {await failure_text(case, exc)}, not a refusal"
        )
    if exact_isinstance(outcome, (str, NeedsInput)):
        return f"{refused}, and an object turn was taken as a {type_name(outcome)}"
    shown = await touch(case, lambda: type_name(outcome))
    raise Wrong(f"an object turn gave a {shown}, not a str or NeedsInput")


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
        return f"the run's AgentStepEvent steps read {steps}"
    raise Wrong(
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
    if not (at_first_call or [logged()])[0]:
        raise Wrong(
            "session_log held no user turn at the first model call, or after the run"
        )
    return "session_log held the user turn at the first model call"


async def _idle_bus_hears_nothing(case: AgentCase, subject: AbstractAgent) -> str:
    """After a traced run, a call on the agent's model outside every run is not heard.

    The call may fail past what the model can answer; the request is published first.
    """
    await traced(case, subject, case.goal, ModelRequestEvent, lambda e: None)
    llm = checked(await touch(case, lambda: subject.llm), ChatModel, "llm")
    heard: List[object] = []
    bus = cast(AgentEventBus, await touch(case, lambda: subject.events))
    handle = bus.subscribe(ModelRequestEvent, heard.append)
    try:
        await bound(case, llm.ainvoke([Message.user("A call outside every run.")]))
    except Exception:  # noqa: BLE001 - only what reached the bus is read
        pass
    finally:
        bus.unsubscribe(handle)
    if heard:
        raise Wrong(
            "a call on its model made after its run, outside every run, reached its bus"
        )
    return (
        "a call on its model outside every run reached no ModelRequestEvent on its bus"
    )


async def _paused(case: AgentCase, subject: AbstractAgent) -> NeedsInput:
    outcome = await answered(case, lambda: subject.arun(case.pause_goal))
    if not exact_isinstance(outcome, NeedsInput) or not outcome.requests:
        shown = await touch(case, lambda: type_name(outcome))
        raise Wrong(
            f"arun answered pause_goal with a {shown}, not a NeedsInput with a request"
        )
    return outcome


async def _finished(case: AgentCase, subject: AbstractAgent, outcome: object) -> str:
    """How the run ended once every request is answered allowed; Wrong unless in an answer."""
    for _ in range(MOST_PAUSES):
        if not exact_isinstance(outcome, NeedsInput):
            break
        answers = ResumeInput(
            tuple(InputResponse(r.request_id, allowed=True) for r in outcome.requests)
        )
        outcome = await answered(case, lambda: subject.arun(answers))
    return await _answer(case, outcome, "the answers to its requests")


async def _answers_continue(case: AgentCase, subject: AbstractAgent) -> str:
    return await _finished(case, subject, await _paused(case, subject))


async def _refused(case: AgentCase, subject: AbstractAgent, when: str) -> str:
    try:
        outcome = await answered(case, lambda: subject.arun(_STRAY))
    except Exception as exc:
        if exact_isinstance(exc, PauseRefused):
            return f"an answer to no request {when} raised PauseRefused"
        shown = await failure_text(case, exc)
        raise Wrong(f"an answer to no request {when} raised {shown}") from None
    shown = await touch(case, lambda: type_name(outcome))
    raise Wrong(f"an answer to no request {when} gave a {shown}, not PauseRefused")


async def _answers_refused(case: AgentCase, subject: AbstractAgent) -> str:
    paused = await _paused(case, subject)
    log = await touch(case, lambda: subject.session_log)
    before = await touch(case, lambda: None if log is None else log.position)
    refused = await _refused(case, subject, "during a pause")
    if await touch(case, lambda: None if log is None else log.position) != before:
        raise Wrong("a refused answer wrote to session_log")
    return f"{refused} and wrote nothing; {await _finished(case, subject, paused)}"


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
    if unread:
        raise Wrong(
            f"the tool sources were not read for {len(unread)} of the run's steps"
        )
    return "the tool sources were read for each of the run's steps"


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
            return "a run whose call was denied with ends_run raised AuthorizationDeniedError"
        shown = await failure_text(case, exc)
        raise Wrong(f"a run whose call was denied raised {shown}") from None
    shown = await touch(case, lambda: type_name(outcome))
    raise Wrong(f"a run whose call was denied with ends_run went on and gave a {shown}")


async def _runs_as_a_worker(case: AgentCase, subject: AbstractAgent) -> str:
    post = await delegated(case, subject, case.goal)
    if post.succeeded:
        return f"a manager's delegation of goal settled with {quoted(post.observation)}"
    raise Wrong(f"the delegation of goal failed: {post.observation}")


async def _pause_in_a_delegation(case: AgentCase, subject: AbstractAgent) -> str:
    """The delegated pause_goal settles, answered or as a typed failed call.

    Inside a delegation nobody can be asked, so an agent whose asks go
    through fairlib's executor answers, and one that returns NeedsInput fails
    the call; delegated fails the row when the call does not settle.
    """
    post = await delegated(case, subject, case.pause_goal)
    settled = "answered" if post.succeeded else "failed"
    return f"the delegated pause_goal settled as a {settled} call"


async def _runs_in_a_cell(case: AgentCase, subject: AbstractAgent) -> str:
    async def builder(task: TaskSpec, workspace: Path) -> Any:
        return await answered(case, case.make)

    return await in_a_cell(case, builder, minimal_checker, case.goal)


async def _runs_as_a_job(case: AgentCase, subject: AbstractAgent) -> str:
    """Each turn the case declares, run as a job, succeeds with the answer as its result."""
    for goal in (case.goal, case.pause_goal):
        record = None if goal is None else await as_a_job(case, subject, goal=goal)
        if goal is not None and (record is None or not record.result):
            shown = "no record" if record is None else record.status.value
            raise Wrong(f"a job of the turn {quoted(goal)} ended with {shown}")
    return "each turn the case declares ran as a job to its answer"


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
        _row(
            "an_idle_agents_bus_hears_no_model_call",
            "AbstractAgent.events",
            _idle_bus_hears_nothing,
            "events",
            "llm",
        ),
        _row(
            "a_pause_in_a_delegation_settles_the_call",
            _ARUN,
            _pause_in_a_delegation,
            "pause_goal",
        ),
        _row("runs_in_an_evaluation_cell", _AGENT, _runs_in_a_cell, "events"),
        body_check("runs_as_a_job_of_a_job_runner", _ARUN, _runs_as_a_job),
        partners_row(_ARUN, _runs_as_a_worker),
    ),
    subject_type=AbstractAgent,
)


__all__ = ["AgentCase"]
