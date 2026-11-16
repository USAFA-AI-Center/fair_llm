# tests/modules/agent/test_pause.py
"""A top-level run that pauses: its step written at the pause in one append, then NeedsInput."""

import asyncio
import json
from typing import Any, Callable, List, Optional, Sequence, Tuple

import pytest

from fairlib.core.authorization import Allow, Ask, AuthorizationRequest, Decision
from fairlib.core.errors import (
    ConfigurationError,
    FairlibError,
    InputRequired,
    PauseRefused,
    ToolInvocationError,
    ValidatorRejectedError,
)
from fairlib.core.events import (
    AgentRunEndEvent,
    AgentRunStartEvent,
    AuthorizerChainChangedEvent,
    ToolRunStateIgnoredEvent,
    Verdict,
)
from fairlib.core.file_session_store import FileSessionStore
from fairlib.core.generation_options import current_generation_options
from fairlib.core.interfaces.authorizer import Authorizer
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.lifecycle_hooks import LifecycleHooks
from fairlib.core.message import Action, Observation, Thought, ToolCallBatch
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_log import SessionLog
from fairlib.core.session_records import (
    Answered,
    Commit,
    InputRequest,
    InputResponse,
    NeedsInput,
    Pending,
    PendingCall,
    ResumeInput,
    Status,
    Unavailable,
    guard_digest,
)
from fairlib.core.types import SessionStatus, SideEffect, TextResult, VerificationResult
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.core.recorded_run import _Policy, _yes_to
from tests.modules.agent.test_agent_authorizers import (
    PATIENCE,
    _agent,
    _Probe,
    _StepsPlanner,
)
from tests.scripted_channel import ScriptedChannel, yes


class _Writer(_Probe):
    name = "writer"
    side_effect = SideEffect.MUTATING


class _Kept(_Probe):
    """A probe whose state between calls is what state makes of its inputs."""

    name = "kept"

    def __init__(self, state: Callable[[List[str]], Any]) -> None:
        super().__init__()
        self._state = state

    async def run_state(self) -> Any:
        return self._state(self.inputs)


def _asks_the_writer(request: AuthorizationRequest) -> Decision:
    return Ask(f"{request.tool_name}?") if request.tool_name == "writer" else Allow()


def _broken(inputs: List[str]) -> Any:
    raise ZeroDivisionError("no state")


def _step(*calls: str) -> ToolCallBatch:
    """One step of calls written tool:input."""
    return ToolCallBatch(
        thought=Thought(text="t"),
        actions=tuple(Action(c.split(":")[0], {"input": c[-1]}) for c in calls),
    )


def _paused(
    *calls: str, kept: Any = list, **arun: Any
) -> Tuple[SimpleAgent, Any, List[str]]:
    """Run one step of calls under two policies asking for the writer: the person says yes, then is away."""
    seen: List[str] = []

    async def screen(text: str) -> Verdict:
        seen.append(f"screen:{text}")
        return Verdict.approve()

    async def post_tool(context: Any) -> None:
        seen.append(f"hook:{context.tool_name}")

    async def verifier(context: Any) -> VerificationResult:
        seen.append(f"verifier:{context.tool_name}")
        return VerificationResult.approve()

    answers = iter([yes, lambda request: Unavailable()])
    manager = SecurityManager(
        LocalWorkspace(),
        authorizers=[_Policy(n, [], _asks_the_writer) for n in ("first", "second")],
        input_channel=ScriptedChannel(lambda request: next(answers)(request)),
        input_screen=screen,
    )
    agent = _agent(
        _Probe(), _Writer(), _Kept(kept), steps=[_step(*calls)], manager=manager
    )
    agent.events.subscribe(
        AgentRunEndEvent, lambda end: seen.append(f"end:{end.status.value}")
    )
    arun.setdefault("action_verifier", verifier)
    arun.setdefault("lifecycle_hooks", LifecycleHooks(post_tool=post_tool))
    return agent, _go(agent.arun("go", **arun)), seen


def _since_the_request(agent: SimpleAgent) -> List[Any]:
    records = agent.session_log.records
    user = max(i for i, r in enumerate(records) if getattr(r, "kind", "") == "user")
    return list(records[user + 1 :])


def test_a_pause_writes_the_step_in_one_append_and_returns_what_waits() -> None:
    """Settled calls get the screen, the hook and the verifier; a paused or undispatched one gets none."""
    agent, outcome, seen = _paused("kept:a", "writer:b", "probe:c")
    log = agent.session_log
    step, observation, answered, pending = _since_the_request(agent)
    asked = log.records.index(step)
    assert {r.position for r in log.records[asked:]} == {
        step.position + i for i in range(4)
    }
    assert outcome == NeedsInput(log.pending)
    (request,) = outcome.requests
    assert (request.prompt, request.tool_name, request.origin) == (
        "writer?",
        "writer",
        "authorizer",
    )
    assert type(answered) is Answered and answered.response.allowed is True
    _, writer_id, probe_id = step.call_ids
    assert observation.call_ids == step.call_ids[:1]
    assert type(pending) is Pending
    assert [c.call_id for c in pending.calls] == [writer_id, probe_id]
    assert pending.calls[1] == PendingCall(probe_id)
    assert len(pending.calls[0].requests) == 2
    assert seen == [
        "screen:go",
        'screen:{"input":"a"}',
        "screen:a",
        "hook:kept",
        "verifier:kept",
        "end:paused",
    ]
    statuses = [r.status for r in log.records if type(r) is Status]
    assert statuses == [SessionStatus.RUNNING]
    state = pending.run_state
    assert (state.step, len(state.in_step), state.tool_attempts) == (0, 1, 0)
    assert state.callables == ("action_verifier", "lifecycle_hooks")
    assert state.authorizers == ("first", "second")
    assert dict(state.tool_state) == {"kept": ("a",)}
    assert log.status is SessionStatus.PAUSED
    assert isinstance(agent.planner, _StepsPlanner)
    assert agent.planner.calls == 1


@pytest.mark.parametrize(
    ("options", "kept", "refused"),
    [
        ({"seed": object()}, list, ConfigurationError),
        ({}, lambda inputs: {"inputs": object()}, ConfigurationError),
        ({}, _broken, FairlibError),
    ],
    ids=["generation_option", "run_state_not_json", "run_state_raises"],
)
def test_what_stops_the_pending_keeps_the_settled_work_and_ends_typed(
    options: Any, kept: Any, refused: type
) -> None:
    agent, outcome, _ = _paused(
        "kept:a", "writer:b", kept=kept, generation_options=options
    )
    assert isinstance(outcome, refused)
    step, observation, status = _since_the_request(agent)
    assert (step.kind, observation.kind) == ("step", "observation")
    assert (type(status), status.status) == (Status, SessionStatus.FAILED)
    states = [call.state for call in agent.session_log.turn.calls]
    assert states == ["settled", "may_have_started"]


# The resume


class _Outside(_Probe):
    name = "outside"
    side_effect = SideEffect.EXTERNAL


class _Restored(_Kept):
    """A kept probe that records each state it is given back."""

    def __init__(self, name: str) -> None:
        super().__init__(list)
        self.name = name
        self.restored: List[Any] = []

    async def restore_run_state(self, state: Any) -> None:
        self.restored.append(state)


class _Options(_Probe):
    """Answers with the generation options its call runs under."""

    name = "options"

    async def acall(self, tool_input: Any, context: Any) -> Any:
        return TextResult(result=json.dumps(dict(current_generation_options())))


def _go(run: Any) -> Any:
    try:
        return asyncio.run(asyncio.wait_for(run, PATIENCE))
    except FairlibError as exc:
        return exc


def _waiting(
    *calls: str,
    tools: Sequence[AbstractTool] = (),
    policies: Sequence[str] = ("asks",),
    answer: Callable[[AuthorizationRequest], Decision] = _asks_the_writer,
    log: Optional[SessionLog] = None,
    retries: int = 0,
    **arun: Any,
) -> Tuple[SimpleAgent, Any]:
    """An agent whose policies ask for the writer, with nobody there to answer, and what its run gave."""
    manager = SecurityManager(
        LocalWorkspace(), authorizers=[_Policy(n, [], answer) for n in policies]
    )
    tools = tools or (_Probe(), _Writer(), _Options())
    agent = _agent(*tools, steps=[_step(*calls)] if calls else [], manager=manager)
    agent.max_tool_retries = retries
    if log is not None:
        agent.session_log = log
    return agent, _go(agent.arun("go", **arun)) if calls else None


def _appends(agent: SimpleAgent) -> List[List[str]]:
    """Record the record types of each later append to the agent's log."""
    log = agent.session_log
    seen: List[List[str]] = []
    append = log.append

    async def spy(records: Sequence[Any]) -> None:
        seen.append([type(r).__name__ for r in records])
        await append(records)

    log.append = spy
    return seen


def test_a_resume_input_runs_the_answered_call_and_the_run_goes_on() -> None:
    agent, waiting = _waiting("probe:a", "writer:b")
    probe, writer = (
        agent.tool_executor.tool_registry.get_by_name(n) for n in ("probe", "writer")
    )
    assert isinstance(probe, _Probe) and isinstance(writer, _Probe)
    assert isinstance(agent.planner, _StepsPlanner)
    turn = agent.session_log.turn
    assert turn.run_state is not None
    started: List[AgentRunStartEvent] = []
    agent.events.subscribe(AgentRunStartEvent, started.append)
    appends = _appends(agent)
    answers = _yes_to(waiting)
    assert _go(agent.arun(answers)) == "done"
    assert (probe.inputs, writer.inputs, agent.planner.calls) == (["a"], ["b"], 2)
    assert appends == [
        ["Status", "Answered"],
        ["Commit", "Pending"],
        ["Commit", "Status"],
    ]
    (start,) = started
    assert (start.run_id, start.resume, start.input.text) == (
        turn.run_state.run_id,
        answers,
        "go",
    )
    assert agent.session_log.status is SessionStatus.COMPLETED


def test_a_rewrite_that_does_not_validate_is_refused_and_writes_nothing() -> None:
    agent, waiting = _waiting("writer:b")
    records = agent.session_log.records
    outcome = _go(agent.arun(_yes_to(waiting, input=["x"])))
    assert type(outcome) is PauseRefused and "does not validate" in str(outcome)
    assert agent.session_log.records == records
    writer = agent.tool_executor.tool_registry.get_by_name("writer")
    assert isinstance(writer, _Probe) and writer.inputs == []


def test_a_resume_input_on_a_log_with_nothing_unfinished_is_refused() -> None:
    agent, _ = _waiting()
    answers = ResumeInput((InputResponse("a-request", allowed=True),))
    assert type(_go(agent.arun(answers))) is PauseRefused
    assert agent.session_log.records == ()


def test_a_resumed_run_keeps_its_options_and_retries_and_not_the_keywords() -> None:
    async def rejects(answer: str) -> Any:
        return Verdict.reject("no")

    agent, waiting = _waiting(
        "writer:b",
        "options:c",
        validator=rejects,
        max_retries=0,
        generation_options={"seed": 7},
    )
    outcome = _go(agent.arun(_yes_to(waiting), validator=rejects, max_retries=5))
    assert type(outcome) is ValidatorRejectedError and outcome.attempt_count == 1
    observed = [
        r.content.tool_output
        for r in agent.session_log.records
        if isinstance(r, Commit) and isinstance(r.content, Observation)
    ]
    assert json.loads(observed[-1]) == {"seed": 7}


def test_a_later_process_restores_the_run_and_says_what_changed(tmp_path: Any) -> None:
    async def opened() -> SessionLog:
        return await SessionLog.open(FileSessionStore(tmp_path), "s1")

    tools = (_Outside(), _Writer(), _Restored("kept"), _Restored("gone"))
    _, waiting = _waiting(
        "outside:a", "writer:b", tools=tools, log=asyncio.run(opened())
    )
    later = (_Writer(), _Restored("kept"))
    agent, _ = _waiting(
        tools=later, policies=("asks", "added"), log=asyncio.run(opened())
    )
    seen: List[Any] = []
    for kind in (ToolRunStateIgnoredEvent, AuthorizerChainChangedEvent):
        agent.events.subscribe(kind, seen.append)
    assert _go(agent.arun(_yes_to(waiting))) == "done"
    assert later[1].restored == [[]] and later[0].inputs == ["b"]
    assert seen == [
        ToolRunStateIgnoredEvent(tool_name="gone"),
        AuthorizerChainChangedEvent(saved=("asks",), current=("asks", "added")),
    ]
    assert agent.tool_executor.security_manager is not None
    assert agent.tool_executor.security_manager.get_external_tool_count() == 1


def test_a_refusal_on_a_resume_pass_keeps_the_pass_settled_work_then_raises() -> None:
    def answer(request: AuthorizationRequest) -> Decision:
        if request.tool_input == {"input": "c"}:
            raise ZeroDivisionError("refused")
        return _asks_the_writer(request)

    agent, waiting = _waiting("writer:b", "probe:x", answer=answer)
    outcome = _go(agent.arun(_yes_to(waiting, input="c")))
    assert type(outcome) is ConfigurationError
    *_, observation, status = agent.session_log.records
    assert isinstance(observation, Commit) and isinstance(status, Status)
    assert isinstance(observation.content, Observation)
    assert (observation.kind, observation.content.tool_output) == ("observation", "x")
    assert status.status is SessionStatus.FAILED
    states = [call.state for call in agent.session_log.turn.calls]
    assert states == ["answered", "settled"]


def test_a_resume_after_a_refused_pass_keeps_each_entry_on_its_own_call() -> None:
    """The refused pass keeps no entry, and the call settled at the pause keeps its own."""
    refusing = [True]

    def answer(request: AuthorizationRequest) -> Decision:
        if request.tool_input == {"input": "x"} and refusing:
            raise ZeroDivisionError("refused")
        return Ask("?") if request.tool_input["input"] in "ab" else Allow()

    agent, waiting = _waiting("probe:a", "probe:b", "probe:c", answer=answer)
    assert isinstance(agent.planner, _StepsPlanner)
    agent.planner._steps.insert(0, _step("probe:a"))
    rewrite = {"b": {"input": "x"}}
    answers = ResumeInput(
        tuple(
            InputResponse(r.request_id, True, rewrite.get(r.tool_input["input"]))
            for r in waiting.requests
        )
    )
    assert type(_go(agent.arun(answers))) is ConfigurationError
    refusing.clear()
    assert type(_go(agent.arun("go", resume=True))) is NeedsInput
    records = agent.session_log.records
    seen = {
        r.call_ids: r.content.tool_output
        for r in records
        if isinstance(r, Commit) and isinstance(r.content, Observation)
    }
    step = next(r for r in records if isinstance(r, Commit) and r.kind == "step")
    assert isinstance(step.content, ToolCallBatch)
    state = agent.session_log.turn.run_state
    assert state is not None
    assert state.tool_attempts == 2
    assert state.guard == tuple(
        guard_digest("probe", asked.tool_input, seen[(call_id,)])
        for asked, call_id in zip(step.content.actions[1:], step.call_ids[1:])
    )


class _NamedOnce(Authorizer):
    """Answers its name once, at the check, and raises on every later read."""

    def __init__(self) -> None:
        self.reads = 0

    @property
    def name(self) -> str:  # pyright: ignore[reportIncompatibleVariableOverride]
        self.reads += 1
        if self.reads > 1:
            raise ZeroDivisionError("no name")
        return "once"

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        return Allow()


def test_a_name_that_raises_after_the_check_is_saved_as_its_type() -> None:
    agent, waiting = _waiting("writer:b", authorizers=[_NamedOnce()])
    assert type(waiting) is NeedsInput
    state = agent.session_log.turn.run_state
    assert state is not None and state.authorizers == ("asks", "_NamedOnce")


class _Asking(_Probe):
    """Times out, asks a question on its retry, and times out again once answered."""

    name = "asking"

    async def acall(self, tool_input: Any, context: Any) -> Any:
        self.inputs.append(tool_input.input)
        if len(self.inputs) == 2:
            raise InputRequired([InputRequest(prompt="Which?")])
        raise ToolInvocationError(
            "timed out", tool_name=self.name, kind=ToolInvocationError.Kind.TIMEOUT
        )


def test_a_resumed_call_counts_the_retries_it_spent_before_the_pause() -> None:
    asking = _Asking()
    agent, waiting = _waiting("asking:a", tools=(asking,), retries=1)
    assert asking.inputs == ["a", "a"]
    turn = agent.session_log.turn
    assert turn.run_state is not None and turn.step is not None
    assert dict(turn.run_state.retries) == {turn.step.call_ids[0]: 1}
    assert _go(agent.arun(_yes_to(waiting))) == "done"
    assert asking.inputs == ["a", "a", "a"]
