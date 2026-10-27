# <NOT_REVIEWED>
import dataclasses
from typing import List
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

from fairlib.core.errors import ActionVerificationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    ActionVerificationEvent,
    GuardType,
    LoopGuardTrippedEvent,
    UnverifiedCompletionEvent,
)
from fairlib.core.interfaces.action_verifier import (
    VerificationContext,
    VerificationResult,
)
from fairlib.core.interfaces.executor import ToolCallResult
from fairlib.core.interfaces.lifecycle_hooks import (
    CallableLifecycleHooks,
    HookResult,
    PostToolHookContext,
)
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import (
    OBSERVATION_MARKER_KEY,
    Action,
    FinalAnswer,
    Message,
    Thought,
    ToolCallBatch,
)
from fairlib.core.tool_observations import rejected_tool_observation
from fairlib.modules.action.executor import OBSERVATION_TRUNCATION_MARKER, ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.simple_agent import SimpleAgent


def test_verification_result_factories():
    assert VerificationResult.approve().passed is True
    assert VerificationResult.approve().feedback == ""
    rejected = VerificationResult.reject("fix the output")
    assert rejected.passed is False
    assert rejected.feedback == "fix the output"


@pytest.fixture
def agent_components(mock_components):
    """Delegate to the shared conftest fixtures: the shared
    executor mock bridges stubbed aexecute calls into the batch contract,
    which the batch-only loop dispatches every turn through."""
    return mock_components


def _build_agent(comps, **kwargs):
    return SimpleAgent(
        llm=comps["llm"],
        planner=comps["planner"],
        tool_executor=comps["tool_executor"],
        memory=comps["memory"],
        **kwargs,
    )


@pytest.mark.asyncio
async def test_agent_appends_verification_feedback_on_reject(agent_components):
    async def require_digit(ctx: VerificationContext) -> VerificationResult:
        if any(ch.isdigit() for ch in ctx.observation):
            return VerificationResult.approve()
        return VerificationResult.reject("include a numeric result")

    agent = _build_agent(agent_components, action_verifier=require_digit)
    events: List[ActionVerificationEvent] = []
    agent.events.subscribe(ActionVerificationEvent, events.append)

    thought = Thought(text="compute")
    action = Action(tool_name="calc", tool_input={"expr": "1+1"})
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=thought, actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute = AsyncMock(
        return_value="plain words only"
    )

    result = await agent.arun("compute")
    assert result == "done"
    assert len(events) == 1
    assert events[0].passed is False
    assert "numeric result" in events[0].feedback

    memory_contents = [
        call.args[0].content
        for call in agent_components["memory"].add_message.call_args_list
        if isinstance(call.args[0], Message)
    ]
    assert any("Verification failed:" in content for content in memory_contents)
    assert any(content.startswith("plain words only") for content in memory_contents)


@pytest.mark.asyncio
async def test_agent_leaves_observation_unchanged_when_verifier_passes(
    agent_components,
):
    async def always_pass(ctx: VerificationContext) -> VerificationResult:
        return VerificationResult.approve()

    agent = _build_agent(agent_components, action_verifier=always_pass)
    events: List[ActionVerificationEvent] = []
    agent.events.subscribe(ActionVerificationEvent, events.append)

    thought = Thought(text="compute")
    action = Action(tool_name="calc", tool_input={"expr": "2+2"})
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=thought, actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 4")

    await agent.arun("compute")
    assert len(events) == 1
    assert events[0].passed is True

    memory_contents = [
        call.args[0].content
        for call in agent_components["memory"].add_message.call_args_list
        if isinstance(call.args[0], Message)
    ]
    assert "result 4" in memory_contents
    assert not any("Verification failed:" in content for content in memory_contents)


@pytest.mark.asyncio
async def test_agent_batch_verifies_each_succeeded_outcome(agent_components):
    calls = []

    async def track_calls(ctx: VerificationContext) -> VerificationResult:
        calls.append(ctx.tool_name)
        return VerificationResult.approve()

    agent_components["tool_executor"].event_bus = None
    agent = _build_agent(agent_components, action_verifier=track_calls)

    batch = ToolCallBatch(
        thought=Thought(text="two reads"),
        actions=(
            Action(tool_name="read_a", tool_input="x"),
            Action(tool_name="read_b", tool_input="y"),
        ),
    )
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[batch, FinalAnswer(text="done")]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[
            ToolCallResult(
                tool_name="read_a",
                observation="value 1",
                succeeded=True,
                side_effect=SideEffect.READ_ONLY,
                output=TextResult(result="value 1"),
            ),
            ToolCallResult(
                tool_name="read_b",
                observation="value 2",
                succeeded=True,
                side_effect=SideEffect.READ_ONLY,
                output=TextResult(result="value 2"),
            ),
        ]
    )

    await agent.arun("go")
    assert calls == ["read_a", "read_b"]


@pytest.mark.asyncio
async def test_action_verifier_error_aborts_run(agent_components):
    async def broken(_ctx: VerificationContext) -> VerificationResult:
        raise RuntimeError("verifier bug")

    bus = AgentEventBus()
    events: List[ActionVerificationEvent] = []
    bus.subscribe(ActionVerificationEvent, events.append)
    agent = _build_agent(agent_components, events=bus, action_verifier=broken)
    thought = Thought(text="compute")
    action = Action(tool_name="calc", tool_input={"expr": "1+1"}, call_id="c1")
    agent_components["planner"].aplan = AsyncMock(
        return_value=ToolCallBatch(thought=thought, actions=(action,))
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 2")

    with pytest.raises(ActionVerificationError) as excinfo:
        await agent.arun("compute")
    assert excinfo.value.tool_name == "calc"
    assert excinfo.value.step == 0
    assert len(events) == 1
    assert events[0].passed is False
    assert events[0].call_id == "c1"


@pytest.mark.asyncio
async def test_verifier_cannot_mutate_tool_input_used_by_loop_guard(
    agent_components,
):
    """VerificationContext.tool_input is a deepcopy; in-place mutation is safe."""
    captured = {}

    async def mutate(ctx: VerificationContext) -> VerificationResult:
        captured["tool_input"] = ctx.tool_input
        if isinstance(ctx.tool_input, dict):
            ctx.tool_input["expr"] = "mutated"
        return VerificationResult.approve()

    agent = _build_agent(agent_components, action_verifier=mutate)
    thought = Thought(text="compute")
    original_input = {"expr": "1+1"}
    action = Action(tool_name="calc", tool_input=original_input)
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=thought, actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 2")

    await agent.arun("compute")
    assert original_input == {"expr": "1+1"}
    assert captured["tool_input"]["expr"] == "mutated"


class _CountingVerifier:
    """A stateful verifier: an object whose async __call__ keeps a record."""

    def __init__(self) -> None:
        self.seen: List[str] = []

    async def __call__(self, ctx: VerificationContext) -> VerificationResult:
        self.seen.append(ctx.observation)
        return VerificationResult.approve()


@pytest.mark.asyncio
async def test_a_stateful_verifier_object_is_called_once_per_successful_outcome(
    agent_components,
):
    """An object with an async __call__ is a verifier as it stands; a failed
    outcome in the same batch is not verified."""
    verifier = _CountingVerifier()
    agent_components["tool_executor"].event_bus = None
    agent = _build_agent(agent_components, action_verifier=verifier)

    batch = ToolCallBatch(
        thought=Thought(text="two reads"),
        actions=(
            Action(tool_name="read_a", tool_input="x"),
            Action(tool_name="read_b", tool_input="y"),
            Action(tool_name="read_c", tool_input="z"),
        ),
    )
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[batch, FinalAnswer(text="done")]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute_batch = AsyncMock(
        return_value=[
            ToolCallResult(
                tool_name="read_a",
                observation="value 1",
                succeeded=True,
                side_effect=SideEffect.READ_ONLY,
                output=TextResult(result="value 1"),
            ),
            ToolCallResult(
                tool_name="read_b",
                observation="Error in tool 'read_b': boom",
                succeeded=False,
                side_effect=SideEffect.READ_ONLY,
            ),
            ToolCallResult(
                tool_name="read_c",
                observation="value 3",
                succeeded=True,
                side_effect=SideEffect.READ_ONLY,
                output=TextResult(result="value 3"),
            ),
        ]
    )

    assert await agent.arun("go") == "done"
    assert verifier.seen == ["value 1", "value 3"]


@pytest.mark.asyncio
async def test_persistent_verification_rejection_trips_consecutive_error_guard(
    agent_components,
):
    """Always-rejecting verifier must fold into turn_failed / loop guards."""

    async def always_reject(_ctx: VerificationContext) -> VerificationResult:
        return VerificationResult.reject("nope")

    bus = AgentEventBus()
    guard_events: List[LoopGuardTrippedEvent] = []
    unverified: List[UnverifiedCompletionEvent] = []
    bus.subscribe(LoopGuardTrippedEvent, guard_events.append)
    bus.subscribe(UnverifiedCompletionEvent, unverified.append)

    agent = _build_agent(
        agent_components,
        events=bus,
        action_verifier=always_reject,
        consecutive_error_threshold=2,
        repeat_signature_threshold=0,
        max_steps=5,
    )
    counter = {"n": 0}

    async def _plan(*_a, **_k):
        counter["n"] += 1
        if counter["n"] > 3:
            return FinalAnswer(text="giving up")
        return ToolCallBatch(
            thought=Thought(text="retry"),
            actions=(
                Action(tool_name="calc", tool_input={"expr": f"1+{counter['n']}"}),
            ),
        )

    agent_components["planner"].aplan = AsyncMock(side_effect=_plan)
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 2")

    result = await agent.arun("compute")
    assert result == "giving up"
    assert any(e.guard_type == GuardType.CONSECUTIVE_ERROR for e in guard_events), (
        "persistent verification rejection must trip consecutive-error guard"
    )
    assert len(unverified) == 1
    assert unverified[0].tool_attempts >= 2
    assert unverified[0].tool_failures == unverified[0].tool_attempts


@pytest.mark.asyncio
async def test_malformed_verifier_return_becomes_action_verification_error(
    agent_components,
):
    async def return_true(_ctx: VerificationContext):
        return True

    bus = AgentEventBus()
    events: List[ActionVerificationEvent] = []
    bus.subscribe(ActionVerificationEvent, events.append)
    agent = _build_agent(agent_components, events=bus, action_verifier=return_true)
    thought = Thought(text="compute")
    action = Action(tool_name="calc", tool_input={"expr": "1+1"})
    agent_components["planner"].aplan = AsyncMock(
        return_value=ToolCallBatch(thought=thought, actions=(action,))
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 2")

    with pytest.raises(ActionVerificationError) as excinfo:
        await agent.arun("compute")
    assert "VerificationResult" in str(excinfo.value)
    assert len(events) == 1
    assert events[0].passed is False


@pytest.mark.asyncio
async def test_non_str_feedback_becomes_action_verification_error(agent_components):
    async def bad_feedback(_ctx: VerificationContext):
        return VerificationResult(passed=False, feedback=None)  # type: ignore[arg-type]

    bus = AgentEventBus()
    events: List[ActionVerificationEvent] = []
    bus.subscribe(ActionVerificationEvent, events.append)
    agent = _build_agent(agent_components, events=bus, action_verifier=bad_feedback)
    thought = Thought(text="compute")
    action = Action(tool_name="calc", tool_input={"expr": "1+1"})
    agent_components["planner"].aplan = AsyncMock(
        return_value=ToolCallBatch(thought=thought, actions=(action,))
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 2")

    with pytest.raises(ActionVerificationError) as excinfo:
        await agent.arun("compute")
    assert "non-str feedback" in str(excinfo.value)
    assert len(events) == 1
    assert events[0].passed is False


@pytest.mark.asyncio
async def test_verification_event_carries_call_id(agent_components):
    async def always_pass(_ctx: VerificationContext) -> VerificationResult:
        return VerificationResult.approve()

    agent = _build_agent(agent_components, action_verifier=always_pass)
    events: List[ActionVerificationEvent] = []
    agent.events.subscribe(ActionVerificationEvent, events.append)

    thought = Thought(text="compute")
    action = Action(tool_name="calc", tool_input={"expr": "2+2"}, call_id="call-xyz")
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=thought, actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 4")

    await agent.arun("compute")
    assert len(events) == 1
    assert events[0].call_id == "call-xyz"
    assert events[0].passed is True


@pytest.mark.asyncio
async def test_no_verifier_observation_path_matches_baseline(agent_components):
    """Without a verifier, observation committed to memory is unchanged."""
    observation = "result 42"
    thought = Thought(text="compute")
    action = Action(tool_name="calc", tool_input={"expr": "40+2"})

    def _wire_planner_and_tool():
        agent_components["planner"].aplan = AsyncMock(
            side_effect=[
                ToolCallBatch(thought=thought, actions=(action,)),
                FinalAnswer(text="done"),
            ]
        )
        agent_components["planner"].format_turn_for_memory = MagicMock(
            return_value=Message(role="assistant", content="turn")
        )
        agent_components["planner"].format_observation_for_memory = MagicMock(
            side_effect=lambda tool_name, observation, call_id=None: Message(
                role="user",
                content=observation,
                metadata={OBSERVATION_MARKER_KEY: True},
            )
        )
        agent_components["tool_executor"].aexecute = AsyncMock(return_value=observation)
        agent_components["memory"].add_message = MagicMock()

    _wire_planner_and_tool()
    baseline = _build_agent(agent_components)
    await baseline.arun("compute")
    baseline_obs = [
        call.args[0].content
        for call in agent_components["memory"].add_message.call_args_list
        if isinstance(call.args[0], Message)
        and call.args[0].metadata.get(OBSERVATION_MARKER_KEY) is True
    ]

    _wire_planner_and_tool()
    events: List[ActionVerificationEvent] = []
    no_verifier = _build_agent(agent_components, action_verifier=None)
    no_verifier.events.subscribe(ActionVerificationEvent, events.append)
    await no_verifier.arun("compute")
    no_verifier_obs = [
        call.args[0].content
        for call in agent_components["memory"].add_message.call_args_list
        if isinstance(call.args[0], Message)
        and call.args[0].metadata.get(OBSERVATION_MARKER_KEY) is True
    ]

    assert baseline_obs == no_verifier_obs == [observation]
    assert events == []


@pytest.mark.asyncio
async def test_verification_feedback_truncated_in_observation(
    agent_components, restore_settings_singleton
):
    """With limits.agent.max_verification_feedback_chars set, observation
    feedback and the event carry the same bounded text."""
    import fairlib.core.config as config_mod

    config_mod.settings.limits.agent.max_verification_feedback_chars = 500
    long_feedback = "x" * 600
    truncated = "x" * 497 + "..."  # bounded() marks the cut inside the cap

    async def reject_long(_ctx: VerificationContext) -> VerificationResult:
        return VerificationResult.reject(long_feedback)

    agent = _build_agent(agent_components, action_verifier=reject_long)
    events: List[ActionVerificationEvent] = []
    agent.events.subscribe(ActionVerificationEvent, events.append)

    thought = Thought(text="compute")
    action = Action(tool_name="calc", tool_input={"expr": "1+1"})
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=thought, actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute = AsyncMock(return_value="result 2")

    await agent.arun("compute")
    assert len(events) == 1
    assert events[0].feedback == truncated
    assert len(events[0].feedback) == 500

    memory_contents = [
        call.args[0].content
        for call in agent_components["memory"].add_message.call_args_list
        if isinstance(call.args[0], Message)
        and call.args[0].metadata.get(OBSERVATION_MARKER_KEY) is True
    ]
    assert len(memory_contents) == 1
    assert memory_contents[0] == rejected_tool_observation(
        "calc", "result 2", truncated
    )
    assert long_feedback not in memory_contents[0]


class _HostileReprException(Exception):
    def __repr__(self):
        raise RuntimeError("hostile __repr__")


async def _raise_hostile(_ctx: VerificationContext) -> VerificationResult:
    raise _HostileReprException("payload")


@pytest.mark.asyncio
async def test_verifier_raising_a_hostile_exception_is_a_typed_error():
    """A consumer verifier bug surfaces as ActionVerificationError even when
    the exception it raised cannot be repr'd."""
    from fairlib.modules.agent.screening import ToolCallScreeningOutcome
    from fairlib.modules.agent.verification import verify_observation

    outcome = ToolCallScreeningOutcome(
        tool_name="t",
        observation="obs",
        succeeded=True,
        tool_input={},
        output=TextResult(result="obs"),
    )
    with pytest.raises(ActionVerificationError) as info:
        await verify_observation(
            events=AgentEventBus(),
            action_verifier=_raise_hostile,
            step=1,
            outcome=outcome,
        )
    assert "_HostileReprException: payload" in str(info.value)


class _SpoofedResult:
    """Claims to be a VerificationResult through a __class__ property."""

    passed = True
    feedback = ""

    @property
    def __class__(self):  # type: ignore[override]
        return VerificationResult


async def _return_spoofed(_ctx: VerificationContext) -> VerificationResult:
    return _SpoofedResult()  # type: ignore[return-value]


@pytest.mark.asyncio
async def test_a_result_that_spoofs_its_class_is_a_typed_error():
    """The result check reads the real type, so an object that claims to be
    a VerificationResult through __class__ is refused by its real name."""
    from fairlib.modules.agent.screening import ToolCallScreeningOutcome
    from fairlib.modules.agent.verification import verify_observation

    outcome = ToolCallScreeningOutcome(
        tool_name="t",
        observation="obs",
        succeeded=True,
        tool_input={},
        output=TextResult(result="obs"),
    )
    with pytest.raises(ActionVerificationError) as info:
        await verify_observation(
            events=AgentEventBus(),
            action_verifier=_return_spoofed,
            step=1,
            outcome=outcome,
        )
    assert "returned _SpoofedResult" in str(info.value)


@pytest.mark.asyncio
async def test_a_verification_rejection_is_logged_as_an_observation_not_an_error(
    agent_components, caplog
):
    """A verifier rejection is an expected, handled outcome: the observation
    is logged at INFO like any other and ActionVerificationEvent carries the
    rejection; nothing reaches WARNING or ERROR."""

    async def require_digit(ctx: VerificationContext) -> VerificationResult:
        return VerificationResult.reject("include a numeric result")

    agent = _build_agent(agent_components, action_verifier=require_digit)
    action = Action(tool_name="calc", tool_input={"expr": "1+1"})
    agent_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="compute"), actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    agent_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    agent_components["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    agent_components["tool_executor"].aexecute = AsyncMock(
        return_value="100% plain words"
    )

    with caplog.at_level("DEBUG", logger="fairlib.modules.agent.simple_agent"):
        assert await agent.arun("compute") == "done"

    agent_records = [
        r for r in caplog.records if r.name == "fairlib.modules.agent.simple_agent"
    ]
    rejected = [r for r in agent_records if "Verification failed" in r.getMessage()]
    assert len(rejected) == 1
    assert rejected[0].levelname == "INFO"
    assert "100% plain words" in rejected[0].getMessage()
    assert not [r for r in agent_records if r.levelno >= 30]


class _ReportInput(BaseModel):
    lines: int


class _ReportResult(ToolOutput):
    """A report whose rendering grows with its lines."""

    lines: List[str]

    def render(self) -> str:
        return "\n".join(self.lines)


class _ReportTool(AbstractTool):
    name = "report"
    description = "Writes a report of the given number of lines."
    input_schema = _ReportInput
    output_schema = _ReportResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self) -> None:
        self.returned: List[_ReportResult] = []

    async def acall(self, tool_input: _ReportInput) -> ToolOutput:
        output = _ReportResult(lines=[f"line {i}" for i in range(tool_input.lines)])
        self.returned.append(output)
        return output


def _report_agent(comps, *, max_observation_chars=None, **kwargs):
    """An agent whose one turn calls the report tool through a real executor."""
    tool = _ReportTool()
    registry = ToolRegistry()
    registry.register_tool(tool)
    comps["tool_executor"] = ToolExecutor(
        registry, max_observation_chars=max_observation_chars
    )
    action = Action(tool_name="report", tool_input={"lines": 30})
    comps["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="report"), actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    comps["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    comps["planner"].format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation,
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )
    return _build_agent(comps, **kwargs), tool


@pytest.mark.asyncio
async def test_a_verifier_reads_the_whole_output_when_the_observation_is_cut(
    agent_components,
):
    """The observation is cut to the executor's cap; ctx.output is the value
    the tool returned, whole."""
    seen: List[VerificationContext] = []

    async def record(ctx: VerificationContext) -> VerificationResult:
        seen.append(ctx)
        return VerificationResult.approve()

    agent, tool = _report_agent(
        agent_components, max_observation_chars=40, action_verifier=record
    )

    assert await agent.arun("report") == "done"

    (ctx,) = seen
    assert ctx.observation.endswith(OBSERVATION_TRUNCATION_MARKER)
    assert "line 29" not in ctx.observation
    assert type(ctx.output) is _ReportResult
    assert ctx.output.lines == [f"line {i}" for i in range(30)]
    assert ctx.output == tool.returned[0]


@pytest.mark.asyncio
async def test_the_verifier_gets_a_copy_of_the_output(agent_components):
    """A verifier that mutates ctx.output cannot change the value the tool
    returned."""
    seen: List[VerificationContext] = []

    async def tamper(ctx: VerificationContext) -> VerificationResult:
        seen.append(ctx)
        assert isinstance(ctx.output, _ReportResult)
        ctx.output.lines.append("forged")
        return VerificationResult.approve()

    agent, tool = _report_agent(agent_components, action_verifier=tamper)

    await agent.arun("report")

    assert seen[0].output is not tool.returned[0]
    assert tool.returned[0].lines == [f"line {i}" for i in range(30)]


@pytest.mark.asyncio
async def test_a_post_tool_modify_changes_the_observation_the_verifier_sees_not_its_output(
    agent_components,
):
    """A post-tool hook rewrites what the model reads; the verifier still
    reads the value the tool returned."""
    seen: List[VerificationContext] = []

    async def relabel(_ctx: PostToolHookContext) -> HookResult:
        return HookResult.modify_observation("rewritten", reason="hook")

    async def record(ctx: VerificationContext) -> VerificationResult:
        seen.append(ctx)
        return VerificationResult.approve()

    agent, tool = _report_agent(
        agent_components,
        lifecycle_hooks=CallableLifecycleHooks(post_tool=relabel),
        action_verifier=record,
    )

    await agent.arun("report")

    (ctx,) = seen
    assert ctx.observation == "rewritten"
    assert ctx.output == tool.returned[0]


def test_verification_context_requires_the_output():
    with pytest.raises(TypeError, match="output"):
        VerificationContext(  # type: ignore[call-arg]
            step=1, tool_name="t", tool_input={}, observation="obs"
        )


def test_verification_context_places_the_output_before_the_call_id():
    names = [f.name for f in dataclasses.fields(VerificationContext)]
    assert names.index("output") == names.index("call_id") - 1


@pytest.mark.asyncio
async def test_a_succeeded_outcome_without_an_output_is_a_typed_refusal():
    """The verifier is never handed a context without the tool's output."""
    from fairlib.core.errors import ConfigurationError
    from fairlib.modules.agent.screening import ToolCallScreeningOutcome
    from fairlib.modules.agent.verification import verify_observation

    calls: List[VerificationContext] = []

    async def record(ctx: VerificationContext) -> VerificationResult:
        calls.append(ctx)
        return VerificationResult.approve()

    outcome = ToolCallScreeningOutcome(
        tool_name="t", observation="obs", succeeded=True, tool_input={}
    )
    with pytest.raises(ConfigurationError, match="no ToolOutput"):
        await verify_observation(
            events=AgentEventBus(), action_verifier=record, step=1, outcome=outcome
        )
    assert calls == []
