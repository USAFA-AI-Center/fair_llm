# <NOT_REVIEWED>
"""Authorizers on an agent run: the per-run list, its reach into delegated runs, and a worker's refusal ending the run above it."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Callable, List, Optional

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.authorization import (
    Allow,
    Ask,
    AuthorizationRequest,
    Decision,
    Deny,
)
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import (
    AuthorizationDeniedError,
    ConfigurationError,
    FairlibError,
    InputRequired,
    ToolInputValidationError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    AuthorizationEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
)
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.authorizer import Authorizer
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Message,
    Thought,
    ToolCallBatch,
    observation_text,
)
from fairlib.core.security_context import is_security_refusal
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_records import InputRequest
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    ModelNeeds,
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_manager import build_worker_manager
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.modules.planning.scripted_model import reply_model
from tests.scripted_channel import ScriptedChannel, no, yes

PATIENCE = 5.0


class _Probe(AbstractTool):
    """Echoes its input and records each call."""

    name = "probe"
    description = "Echoes its input."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self) -> None:
        self.inputs: List[str] = []

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        self.inputs.append(tool_input.input)
        return TextResult(result=tool_input.input)


class _Policy(Authorizer):
    """Records each request in a shared log under its name and answers with a function of it."""

    def __init__(
        self,
        name: str,
        log: List[str],
        answer: Callable[[AuthorizationRequest], Decision] = lambda request: Allow(),
    ) -> None:
        self.name = name
        self._log = log
        self._answer = answer
        self.requests: List[AuthorizationRequest] = []

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        self.requests.append(request)
        self._log.append(f"{self.name}:{request.tool_name}")
        return self._answer(request)


class _Raises(Authorizer):
    """Raises the given exception for a call of the probe and allows every other call."""

    name = "raises"

    def __init__(self, error: BaseException) -> None:
        self.error = error

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        if request.tool_name == "probe":
            raise self.error
        return Allow()


class _StepsPlanner(AbstractPlanner):
    """Plays the given steps in order, then a final answer, counting its calls."""

    model_needs = ModelNeeds()

    def __init__(self, steps: List[ToolCallBatch], answer: str = "done") -> None:
        self._script = list(steps)
        self._steps: List[Any] = []
        self._answer = answer
        self.calls = 0

    def _next(self) -> Any:
        self.calls += 1
        if not self._steps:
            self._steps = [*self._script, FinalAnswer(text=self._answer)]
        return self._steps.pop(0)

    async def aplan(self, history, request, *, step, generation_options):
        return self._next()

    def render_step(self, step) -> Message:
        if isinstance(step, FinalAnswer):
            return Message.assistant(f"final:{step.text}")
        names = ",".join(f"{a.tool_name}({a.tool_input})" for a in step.actions)
        return Message.assistant(f"calls:{names}")

    def render_observation(
        self, tool_name: str, observation: str, call_id: str | None = None
    ) -> Message:
        return Message.user(observation_text(tool_name, observation))


def _turn(tool_name: str, tool_input: Any) -> ToolCallBatch:
    return ToolCallBatch(
        thought=Thought(text="t"),
        actions=(Action(tool_name=tool_name, tool_input=tool_input),),
    )


def _agent(
    *tools: AbstractTool,
    steps: List[ToolCallBatch],
    manager: Optional[SecurityManager] = None,
) -> SimpleAgent:
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    bus = AgentEventBus()
    return SimpleAgent(
        llm=ChatModel(ScriptedAdapter([])),
        planner=_StepsPlanner(steps),
        tool_executor=ToolExecutor(registry, manager, events=bus),
        events=bus,
        max_steps=len(steps) + 2,
    )


def _probe_worker(
    probe: _Probe, manager: Optional[SecurityManager] = None
) -> SimpleAgent:
    return _agent(probe, steps=[_turn("probe", {"input": "work"})], manager=manager)


def _delegating(worker: AbstractAgent, name: str = "worker") -> SimpleAgent:
    tool = WorkerAgentTool(worker, name=name, description="Delegates.")
    return _agent(tool, steps=[_turn(name, {"subtask": "do it"})])


def _run(agent: AbstractAgent, **kwargs: Any) -> Any:
    return asyncio.run(asyncio.wait_for(agent.arun("go", **kwargs), PATIENCE))


def _manager(*authorizers: Authorizer) -> SecurityManager:
    return SecurityManager(LocalWorkspace(), authorizers=authorizers)


class _AwaitsAnAgent(AbstractTool):
    """A delegating tool of an adopter's own: it awaits an agent and passes it nothing but the subtask."""

    name = "awaits_an_agent"
    description = "Hands its input to another agent."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL

    def __init__(self, worker: AbstractAgent, **arun_kwargs: Any) -> None:
        self.worker = worker
        self.arun_kwargs = arun_kwargs

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        answer = await self.worker.arun(tool_input.input, **self.arun_kwargs)
        return TextResult(result=str(answer))


# The per-run list


def test_arun_adds_its_authorizers_for_the_run_and_the_request_carries_the_step() -> (
    None
):
    log: List[str] = []
    policy = _Policy("per_run", log)
    agent = _agent(_Probe(), steps=[_turn("probe", {"input": "a"})])
    steps: List[Optional[int]] = []
    agent.events.subscribe(ToolCallPreEvent, lambda event: steps.append(event.step))
    assert _run(agent, authorizers=[policy]) == "done"
    assert log == ["per_run:probe"]
    assert [request.step for request in policy.requests] == steps
    assert steps and steps[0] is not None


def test_a_later_run_without_the_list_does_not_meet_it() -> None:
    log: List[str] = []
    agent = _agent(_Probe(), steps=[_turn("probe", {"input": "a"})])
    assert _run(agent, authorizers=[_Policy("per_run", log)]) == "done"
    assert _run(agent) == "done"
    assert log == ["per_run:probe"]


def test_a_list_that_is_not_authorizers_is_refused_before_any_model_call() -> None:
    agent = _agent(_Probe(), steps=[_turn("probe", {"input": "a"})])
    with pytest.raises(ConfigurationError):
        _run(agent, authorizers=[object()])
    planner = agent.planner
    assert isinstance(planner, _StepsPlanner)
    assert planner.calls == 0


# Reach into delegated runs


def test_a_per_run_list_reaches_a_workers_tools_through_worker_agent_tool() -> None:
    log: List[str] = []
    probe = _Probe()
    manager = _delegating(_probe_worker(probe))
    policy = _Policy("per_run", log)
    assert _run(manager, authorizers=[policy]) == "done"
    assert probe.inputs == ["work"]
    assert log == ["per_run:worker", "per_run:probe"]
    delegation, worker_call = policy.requests
    assert delegation.run_id != worker_call.run_id


def test_a_delegated_call_meets_its_managers_then_those_passed_down_then_its_own() -> (
    None
):
    log: List[str] = []
    probe = _Probe()
    worker = _probe_worker(probe, manager=_manager(_Policy("worker_manager", log)))
    tool = _AwaitsAnAgent(worker, authorizers=[_Policy("worker_run", log)])
    agent = _agent(tool, steps=[_turn("awaits_an_agent", {"input": "do it"})])
    assert _run(agent, authorizers=[_Policy("per_run", log)]) == "done"
    assert probe.inputs == ["work"]
    assert log == [
        "per_run:awaits_an_agent",
        "worker_manager:probe",
        "per_run:probe",
        "worker_run:probe",
    ]


def test_a_list_passed_down_reaches_two_levels_of_delegation() -> None:
    log: List[str] = []
    probe = _Probe()
    middle = _delegating(_probe_worker(probe), name="inner")
    outer = _delegating(middle, name="middle")
    assert _run(outer, authorizers=[_Policy("per_run", log)]) == "done"
    assert log == ["per_run:middle", "per_run:inner", "per_run:probe"]


def _team(
    probe: _Probe, manager: SecurityManager, worker_manager: Optional[SecurityManager]
) -> SimpleAgent:
    worker = _probe_worker(probe, manager=worker_manager)
    tool = WorkerAgentTool(worker, name="worker", description="Delegates.")
    model: ChatModel = reply_model(
        json.dumps(
            {
                "thought": "delegate",
                "actions": [{"tool_name": "worker", "tool_input": {"subtask": "go"}}],
            }
        ),
        json.dumps(
            {
                "thought": "done",
                "actions": [
                    {"tool_name": "final_answer", "tool_input": {"text": "done"}}
                ],
            }
        ),
    )
    return build_worker_manager(model, [tool], security_manager=manager)


def test_a_managers_chain_reaches_a_worker_through_its_derived_manager() -> None:
    log: List[str] = []
    probe = _Probe()
    team = _team(probe, _manager(_Policy("manager", log)), None)
    assert _run(team) == "done"
    assert probe.inputs == ["work"]
    assert log == ["manager:worker", "manager:probe"]


def test_a_worker_that_keeps_its_own_manager_keeps_that_managers_chain() -> None:
    log: List[str] = []
    probe = _Probe()
    team = _team(
        probe, _manager(_Policy("manager", log)), _manager(_Policy("own", log))
    )
    assert _run(team) == "done"
    assert probe.inputs == ["work"]
    assert log == ["manager:worker", "own:probe"]


# A worker's refusal ends the run above it


def _deny_probe(request: AuthorizationRequest) -> Decision:
    if request.tool_name == "probe":
        return Deny("no probing here", ends_run=True)
    return Allow()


def _manager_read(agent: SimpleAgent) -> str:
    return "\n".join(str(m.text) for m in agent.transcript.messages)


def test_a_workers_run_ending_deny_crosses_the_delegation_and_ends_the_managers_run() -> (
    None
):
    log: List[str] = []
    probe = _Probe()
    worker = _probe_worker(probe, manager=_manager(_Policy("deny", log, _deny_probe)))
    manager = _delegating(worker)
    with pytest.raises(AuthorizationDeniedError) as caught:
        _run(manager)
    refusal = caught.value
    assert type(refusal) is AuthorizationDeniedError
    assert is_security_refusal(refusal)
    assert (refusal.reason, refusal.authorizer, refusal.tool_name) == (
        "no probing here",
        "deny",
        "probe",
    )
    assert probe.inputs == []
    planner = manager.planner
    assert isinstance(planner, _StepsPlanner)
    assert planner.calls == 1
    assert "no probing here" not in _manager_read(manager)


class _Refusal(FairlibError):
    """An adopter's own typed refusal."""


@pytest.mark.parametrize(
    "error",
    [_Refusal("the policy store is down"), RuntimeError("the policy store is down")],
    ids=["fairlib-error", "untyped"],
)
def test_a_worker_authorizer_that_raises_ends_the_managers_run(
    error: BaseException,
) -> None:
    probe = _Probe()
    worker = _probe_worker(probe, manager=_manager(_Raises(error)))
    manager = _delegating(worker)
    with pytest.raises(FairlibError) as caught:
        _run(manager)
    refusal = caught.value
    assert is_security_refusal(refusal)
    if isinstance(error, FairlibError):
        assert refusal is error
    else:
        assert type(refusal) is ConfigurationError
        assert "RuntimeError" in str(refusal)
    assert probe.inputs == []
    planner = manager.planner
    assert isinstance(planner, _StepsPlanner)
    assert planner.calls == 1
    assert "the policy store is down" not in _manager_read(manager)


def test_a_refusal_crosses_two_levels_of_delegation_unchanged() -> None:
    error = _Refusal("refused two levels down")
    probe = _Probe()
    middle = _delegating(_probe_worker(probe), name="inner")
    outer = _delegating(middle, name="middle")
    with pytest.raises(_Refusal) as caught:
        _run(outer, authorizers=[_Raises(error)])
    assert caught.value is error
    assert is_security_refusal(caught.value)
    assert probe.inputs == []
    for agent in (outer, middle):
        planner = agent.planner
        assert isinstance(planner, _StepsPlanner)
        assert planner.calls == 1
    assert "refused two levels down" not in _manager_read(outer)


def test_a_workers_deny_through_an_adopters_delegating_tool_ends_the_run() -> None:
    probe = _Probe()
    worker = _probe_worker(probe)
    tool = _AwaitsAnAgent(worker)
    agent = _agent(tool, steps=[_turn("awaits_an_agent", {"input": "do it"})])
    with pytest.raises(AuthorizationDeniedError) as caught:
        _run(agent, authorizers=[_Policy("deny", [], _deny_probe)])
    assert caught.value.tool_name == "probe"
    assert probe.inputs == []


# A call refused before the chain


def test_an_input_that_is_not_json_data_publishes_the_events_of_a_refused_input() -> (
    None
):
    log: List[str] = []
    probe = _Probe()
    refused = Action(tool_name="probe", tool_input={"input": float("nan")})
    invalid = Action(tool_name="probe", tool_input={"input": ["x"]})
    batch = ToolCallBatch(thought=Thought(text="t"), actions=(refused, invalid))
    agent = _agent(probe, steps=[batch])
    seen: List[Any] = []
    for kind in (ToolCallPreEvent, ToolCallPostEvent, AuthorizationEvent):
        agent.events.subscribe(kind, seen.append)
    assert _run(agent, authorizers=[_Policy("per_run", log)]) == "done"
    assert probe.inputs == []
    assert log == []
    assert [(type(e).__name__, e.call_index) for e in seen] == [
        ("ToolCallPreEvent", 0),
        ("ToolCallPostEvent", 0),
        ("ToolCallPreEvent", 1),
        ("ToolCallPostEvent", 1),
    ]
    pre, post = seen[0], seen[1]
    assert pre.tool_input == post.tool_input == {"refused_input": "dict"}
    assert pre.step == post.step == seen[2].step
    assert post.tool_name == "probe"
    assert post.succeeded is False
    assert type(post.error) is ToolInputValidationError
    assert post.output is None
    assert post.observation in _manager_read(agent)
    assert type(seen[3].error) is ToolInputValidationError


def test_a_refused_inputs_events_name_the_run_and_the_stored_call() -> None:
    """The agent's own pair for a refused input joins the executor's on the same ids."""
    from fairlib.core.events import AgentRunStartEvent
    from fairlib.core.session_records import Commit

    probe = _Probe()
    refused = Action(tool_name="probe", tool_input={"input": float("nan")})
    invalid = Action(tool_name="probe", tool_input={"input": ["x"]})
    batch = ToolCallBatch(thought=Thought(text="t"), actions=(refused, invalid))
    agent = _agent(probe, steps=[batch])
    seen: List[Any] = []
    for kind in (ToolCallPreEvent, ToolCallPostEvent, AgentRunStartEvent, Commit):
        agent.events.subscribe(kind, seen.append)
    assert _run(agent) == "done"
    (start,) = [e for e in seen if isinstance(e, AgentRunStartEvent)]
    step = next(e for e in seen if isinstance(e, Commit) and e.kind == "step")
    tool_events = [
        e for e in seen if isinstance(e, (ToolCallPreEvent, ToolCallPostEvent))
    ]
    assert {e.run_id for e in tool_events} == {start.run_id}
    assert [e.call_id for e in tool_events] == [
        step.call_ids[0],
        step.call_ids[0],
        step.call_ids[1],
        step.call_ids[1],
    ]


# A person's input: the Ask in a worker, and a pause at the top level


def _ask_probe(request: AuthorizationRequest) -> Decision:
    if request.tool_name == "probe":
        return Ask("May the probe run?")
    return Allow()


class _Asks(_Probe):
    """A tool that asks a person for input before it does anything."""

    name = "asks"

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        self.inputs.append(tool_input.input)
        raise InputRequired([InputRequest(prompt="Which region?")], state=None)


def _shared_team(
    worker: SimpleAgent,
    manager: SecurityManager,
    capability_bag: Optional[CapabilityBag] = None,
) -> SimpleAgent:
    tool = WorkerAgentTool(worker, name="worker", description="Delegates.")
    model: ChatModel = reply_model(
        json.dumps(
            {
                "thought": "delegate",
                "actions": [{"tool_name": "worker", "tool_input": {"subtask": "go"}}],
            }
        ),
        json.dumps(
            {
                "thought": "done",
                "actions": [
                    {"tool_name": "final_answer", "tool_input": {"text": "done"}}
                ],
            }
        ),
    )
    return build_worker_manager(
        model, [tool], security_manager=manager, capability_bag=capability_bag
    )


def _heard(agent: SimpleAgent) -> List[Any]:
    heard: List[Any] = []
    agent.events.subscribe(ToolCallPostEvent, heard.append)
    agent.events.subscribe(AuthorizationEvent, heard.append)
    return heard


def _of(heard: List[Any], kind: type, tool_name: str) -> List[Any]:
    return [e for e in heard if type(e) is kind and e.tool_name == tool_name]


def test_a_workers_ask_with_no_channel_is_a_deny_and_the_managers_run_stays_green() -> (
    None
):
    """Rule 7 through the real WorkerAgentTool and SimpleAgent, by the ambient value."""
    log: List[str] = []
    probe = _Probe()
    worker = _probe_worker(probe)
    in_worker = _heard(worker)
    team = _shared_team(worker, _manager(_Policy("asks", log, _ask_probe)))
    above = _heard(team)
    assert _run(team) == "done"
    assert probe.inputs == []
    assert log == ["asks:worker", "asks:probe"]
    (verdict,) = _of(in_worker, AuthorizationEvent, "probe")
    assert (verdict.kind, verdict.reason) == (
        "deny",
        "It needs a person's approval, and nobody could be asked.",
    )
    (post,) = _of(in_worker, ToolCallPostEvent, "probe")
    assert (post.succeeded, post.paused) == (False, False)
    assert type(post.error) is ToolInvocationError
    assert post.error.kind is ToolInvocationError.Kind.REFUSED
    assert "nobody could be asked" in post.observation
    (delegation,) = _of(above, ToolCallPostEvent, "worker")
    assert (delegation.succeeded, delegation.paused) == (True, False)


def test_a_workers_tool_that_asks_for_input_is_a_failed_call_in_the_delegation() -> (
    None
):
    tool = _Asks()
    worker = _agent(tool, steps=[_turn("asks", {"input": "x"})])
    in_worker = _heard(worker)
    team = _shared_team(worker, _manager())
    above = _heard(team)
    assert _run(team) == "done"
    assert tool.inputs == ["x"]
    (post,) = _of(in_worker, ToolCallPostEvent, "asks")
    assert (post.succeeded, post.paused) == (False, False)
    assert post.error is not None
    assert post.error.kind is ToolInvocationError.Kind.UNKNOWN
    assert "nobody can be asked inside a delegation" in post.observation
    (delegation,) = _of(above, ToolCallPostEvent, "worker")
    assert (delegation.succeeded, delegation.paused) == (True, False)


@pytest.mark.parametrize("bagged", [False, True])
@pytest.mark.parametrize("allowed", [True, False])
def test_a_worker_asks_through_the_channel_its_derived_manager_shares(
    allowed: bool, bagged: bool
) -> None:
    log: List[str] = []
    probe = _Probe()
    channel = ScriptedChannel(yes if allowed else no)
    worker = _probe_worker(probe)
    in_worker = _heard(worker)
    bag = (
        CapabilityBag.from_grants(
            tools=["worker", "probe"],
            models=["scripted", worker.llm.describe_config().model_name],
        )
        if bagged
        else None
    )
    manager = SecurityManager(
        LocalWorkspace(),
        authorizers=[_Policy("asks", log, _ask_probe)],
        input_channel=channel,
        capability_bag=bag,
    )
    assert _run(_shared_team(worker, manager, bag)) == "done"
    (asked,) = channel.requests
    assert (asked.prompt, asked.tool_name, asked.origin) == (
        "May the probe run?",
        "probe",
        "authorizer",
    )
    (verdict,) = _of(in_worker, AuthorizationEvent, "probe")
    assert verdict.decided_by == "person"
    if allowed:
        assert probe.inputs == ["work"]
        assert verdict.kind == "allow"
    else:
        assert probe.inputs == []
        assert verdict.kind == "deny"
        (post,) = _of(in_worker, ToolCallPostEvent, "probe")
        assert "A person did not approve it." in post.observation


def test_a_top_level_agent_reads_a_paused_call_as_a_failed_call() -> None:
    """The agent reads an Ask nobody can answer as a failed call, and the run goes on."""
    log: List[str] = []
    probe = _Probe()
    agent = _agent(
        probe,
        steps=[_turn("probe", {"input": "a"})],
        manager=_manager(_Policy("asks", log, _ask_probe)),
    )
    heard = _heard(agent)
    assert _run(agent) == "done"
    assert probe.inputs == []
    (post,) = _of(heard, ToolCallPostEvent, "probe")
    assert (post.succeeded, post.paused) == (False, True)
    assert post.error is not None
    assert post.error.kind is ToolInvocationError.Kind.PAUSED
    (verdict,) = _of(heard, AuthorizationEvent, "probe")
    assert verdict.kind == "ask"
    assert post.observation in _manager_read(agent)
    assert "is waiting for a person's input" in post.observation
