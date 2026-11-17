# tests/modules/agent/test_action_verifier.py
import dataclasses
from typing import List
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel

from fairlib.core.errors import ActionVerificationError, ToolInvocationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    ActionVerificationEvent,
    UnverifiedCompletionEvent,
)
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.lifecycle_hooks import (
    LifecycleHooks,
    ObservationRewrite,
    PostToolHookContext,
)
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Thought,
    ToolCallBatch,
    observation_text,
)
from fairlib.core.session_log import SessionLog, TranscriptView
from fairlib.core.session_records import Commit
from fairlib.core.tool_executor import OBSERVATION_TRUNCATION_MARKER, ToolExecutor
from fairlib.core.tool_observations import rejected_tool_observation
from fairlib.core.types import (
    SideEffect,
    TextResult,
    ToolCallContext,
    ToolOutput,
    VerificationContext,
    VerificationResult,
)
from tests.modules.agent.conftest import observations, plan, recording_bus, turn
from tests.scripted_tool import ScriptedTool


def test_verification_result_factories():
    assert VerificationResult.approve().passed is True
    assert VerificationResult.approve().feedback == ""
    rejected = VerificationResult.reject("fix the output")
    assert rejected.passed is False
    assert rejected.feedback == "fix the output"


def _calc(expr="1+1", **kwargs):
    return Action(tool_name="calc", tool_input={"expr": expr}, **kwargs)


def _read(name):
    return Action(tool_name=name, tool_input={"input": name})


def _all_texts(comps):
    view = TranscriptView(comps["session_log"], comps["planner"])
    return [message.text for message in view.messages]


@pytest.mark.asyncio
async def test_agent_appends_verification_feedback_on_reject(
    agent_components, build_agent
):
    async def require_digit(ctx: VerificationContext) -> VerificationResult:
        if any(ch.isdigit() for ch in ctx.observation):
            return VerificationResult.approve()
        return VerificationResult.reject("include a numeric result")

    agent = build_agent(
        agent_components,
        tools=[ScriptedTool("calc", "plain words only")],
        action_verifier=require_digit,
    )
    events: List[ActionVerificationEvent] = []
    agent.events.subscribe(ActionVerificationEvent, events.append)
    plan(agent_components, turn(_calc()))

    result = await agent.arun("compute")
    assert result == "done"
    assert len(events) == 1
    assert events[0].passed is False
    assert "numeric result" in events[0].feedback

    (observation,) = observations(agent_components)
    assert observation == observation_text(
        "calc",
        rejected_tool_observation(
            "calc", "plain words only", "include a numeric result"
        ),
    )
    assert "Verification failed:" in observation


@pytest.mark.asyncio
async def test_agent_leaves_observation_unchanged_when_verifier_passes(
    agent_components, build_agent
):
    async def always_pass(ctx: VerificationContext) -> VerificationResult:
        return VerificationResult.approve()

    agent = build_agent(
        agent_components,
        tools=[ScriptedTool("calc", "result 4")],
        action_verifier=always_pass,
    )
    events: List[ActionVerificationEvent] = []
    agent.events.subscribe(ActionVerificationEvent, events.append)
    plan(agent_components, turn(_calc("2+2")))

    await agent.arun("compute")
    assert len(events) == 1
    assert events[0].passed is True

    assert observations(agent_components) == [observation_text("calc", "result 4")]
    assert not any(
        "Verification failed:" in content for content in _all_texts(agent_components)
    )


@pytest.mark.asyncio
async def test_agent_batch_verifies_each_succeeded_outcome(
    agent_components, build_agent
):
    calls = []

    async def track_calls(ctx: VerificationContext) -> VerificationResult:
        calls.append(ctx.tool_name)
        return VerificationResult.approve()

    tools = [ScriptedTool("read_a", "value 1"), ScriptedTool("read_b", "value 2")]
    agent = build_agent(agent_components, tools=tools, action_verifier=track_calls)
    plan(agent_components, turn(_read("read_a"), _read("read_b")))

    await agent.arun("go")
    assert calls == ["read_a", "read_b"]


@pytest.mark.asyncio
async def test_action_verifier_error_aborts_run(agent_components, build_agent):
    async def broken(_ctx: VerificationContext) -> VerificationResult:
        raise RuntimeError("verifier bug")

    bus, events = recording_bus(ActionVerificationEvent)
    agent = build_agent(
        agent_components,
        tools=[ScriptedTool("calc", "result 2")],
        events=bus,
        action_verifier=broken,
    )
    plan(agent_components, turn(_calc(provider_call_id="c1")))

    with pytest.raises(ActionVerificationError) as excinfo:
        await agent.arun("compute")
    assert excinfo.value.tool_name == "calc"
    assert excinfo.value.step == 0
    assert events == []


@pytest.mark.asyncio
async def test_verifier_cannot_mutate_tool_input_used_by_loop_guard(
    agent_components, build_agent
):
    """VerificationContext.tool_input is a deepcopy; in-place mutation is safe."""
    captured = {}

    async def mutate(ctx: VerificationContext) -> VerificationResult:
        captured["tool_input"] = ctx.tool_input
        if isinstance(ctx.tool_input, dict):
            ctx.tool_input["expr"] = "mutated"
        return VerificationResult.approve()

    agent = build_agent(
        agent_components,
        tools=[ScriptedTool("calc", "result 2")],
        action_verifier=mutate,
    )
    action = _calc()
    plan(agent_components, turn(action))

    await agent.arun("compute")
    assert action.tool_input == {"expr": "1+1"}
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
    agent_components, build_agent
):
    """An object with an async __call__ is a verifier as it stands; a failed
    outcome in the same batch is not verified."""
    verifier = _CountingVerifier()
    tools = [
        ScriptedTool("read_a", "value 1"),
        ScriptedTool("read_b", ToolInvocationError("boom", tool_name="read_b")),
        ScriptedTool("read_c", "value 3"),
    ]
    agent = build_agent(agent_components, tools=tools, action_verifier=verifier)
    plan(agent_components, turn(_read("read_a"), _read("read_b"), _read("read_c")))

    assert await agent.arun("go") == "done"
    assert verifier.seen == ["value 1", "value 3"]


@pytest.mark.asyncio
async def test_a_persistent_verification_rejection_counts_every_call_failed(
    agent_components, build_agent
):
    """A rejected call counts as a failed attempt, so the answer is unverified."""

    async def always_reject(_ctx: VerificationContext) -> VerificationResult:
        return VerificationResult.reject("nope")

    bus, unverified = recording_bus(UnverifiedCompletionEvent)

    agent = build_agent(
        agent_components,
        tools=[ScriptedTool("calc", "result 2")],
        events=bus,
        action_verifier=always_reject,
        max_steps=5,
    )
    counter = {"n": 0}

    async def _plan(*_a, **_k):
        counter["n"] += 1
        if counter["n"] > 3:
            return FinalAnswer(text="giving up")
        return ToolCallBatch(
            thought=Thought(text="retry"), actions=(_calc(f"1+{counter['n']}"),)
        )

    agent_components["planner"].aplan = AsyncMock(side_effect=_plan)

    result = await agent.arun("compute")
    assert result == "giving up"
    assert len(unverified) == 1
    assert unverified[0].tool_attempts == 3
    assert unverified[0].tool_failures == 3


async def _return_true(_ctx: VerificationContext):
    return True


async def _bad_feedback(_ctx: VerificationContext):
    return VerificationResult(passed=False, feedback=None)  # pyright: ignore[reportArgumentType]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "verifier, message",
    [(_return_true, "VerificationResult"), (_bad_feedback, "non-str feedback")],
    ids=["malformed-return", "non-str-feedback"],
)
async def test_a_malformed_verifier_result_becomes_action_verification_error(
    agent_components, build_agent, verifier, message
):
    bus, events = recording_bus(ActionVerificationEvent)
    agent = build_agent(
        agent_components,
        tools=[ScriptedTool("calc", "result 2")],
        events=bus,
        action_verifier=verifier,
    )
    plan(agent_components, turn(_calc()))

    with pytest.raises(ActionVerificationError) as excinfo:
        await agent.arun("compute")
    assert message in str(excinfo.value)
    assert events == []


@pytest.mark.asyncio
async def test_verification_event_carries_call_id(agent_components, build_agent):
    """The event carries fairlib's id for the call, never the provider's."""

    async def always_pass(_ctx: VerificationContext) -> VerificationResult:
        return VerificationResult.approve()

    agent = build_agent(
        agent_components,
        tools=[ScriptedTool("calc", "result 4")],
        action_verifier=always_pass,
    )
    events: List[ActionVerificationEvent] = []
    agent.events.subscribe(ActionVerificationEvent, events.append)
    plan(agent_components, turn(_calc("2+2", provider_call_id="call-xyz")))

    await agent.arun("compute")
    assert len(events) == 1
    step_ids = next(
        r.call_ids
        for r in agent.session_log.records
        if isinstance(r, Commit) and r.kind == "step" and r.call_ids
    )
    assert events[0].call_id == step_ids[0] != "call-xyz"
    assert events[0].passed is True


@pytest.mark.asyncio
async def test_no_verifier_observation_path_matches_baseline(
    agent_components, build_agent
):
    """Without a verifier, observation committed to memory is unchanged."""
    observation = "result 42"
    agent_components["tool_registry"].register_tool(ScriptedTool("calc", observation))
    observed = []
    bus, events = recording_bus(ActionVerificationEvent)
    for overrides in ({}, {"action_verifier": None}):
        agent_components["session_log"] = SessionLog()
        agent = build_agent(agent_components, events=bus, **overrides)
        plan(agent_components, turn(_calc("40+2")))
        await agent.arun("compute")
        observed.append(observations(agent_components))

    assert observed == [[observation_text("calc", observation)]] * 2
    assert events == []


@pytest.mark.asyncio
async def test_verification_feedback_truncated_in_observation(
    agent_components, build_agent, restore_settings_singleton
):
    """With limits.agent.max_verification_feedback_chars set, observation
    feedback and the event carry the same bounded text."""
    import fairlib.core.config as config_mod

    config_mod.settings.limits.agent.max_verification_feedback_chars = 500
    long_feedback = "x" * 600
    truncated = "x" * 497 + "..."  # bounded() marks the cut inside the cap

    async def reject_long(_ctx: VerificationContext) -> VerificationResult:
        return VerificationResult.reject(long_feedback)

    agent = build_agent(
        agent_components,
        tools=[ScriptedTool("calc", "result 2")],
        action_verifier=reject_long,
    )
    events: List[ActionVerificationEvent] = []
    agent.events.subscribe(ActionVerificationEvent, events.append)
    plan(agent_components, turn(_calc()))

    await agent.arun("compute")
    assert len(events) == 1
    assert events[0].feedback == truncated
    assert len(events[0].feedback) == 500

    memory_contents = observations(agent_components)
    assert memory_contents == [
        observation_text(
            "calc", rejected_tool_observation("calc", "result 2", truncated)
        )
    ]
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
        call_id="c",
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
    def __class__(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        return VerificationResult


async def _return_spoofed(_ctx: VerificationContext) -> VerificationResult:
    return _SpoofedResult()  # pyright: ignore[reportReturnType]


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
        call_id="c",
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
    agent_components, build_agent, caplog
):
    """A verifier rejection is an expected, handled outcome: the observation
    is logged at INFO like any other and ActionVerificationEvent carries the
    rejection; nothing reaches WARNING or ERROR."""

    async def require_digit(ctx: VerificationContext) -> VerificationResult:
        return VerificationResult.reject("include a numeric result")

    agent = build_agent(
        agent_components,
        tools=[ScriptedTool("calc", "100% plain words")],
        action_verifier=require_digit,
    )
    plan(agent_components, turn(_calc()))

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

    async def acall(
        self, tool_input: _ReportInput, context: ToolCallContext
    ) -> ToolOutput:
        output = _ReportResult(lines=[f"line {i}" for i in range(tool_input.lines)])
        self.returned.append(output)
        return output


def _report_agent(comps, build_agent, *, max_observation_chars=None, **kwargs):
    """An agent whose one turn calls the report tool through a real executor."""
    tool = _ReportTool()
    comps["tool_executor"] = ToolExecutor(
        comps["tool_registry"], max_observation_chars=max_observation_chars
    )
    plan(comps, turn(Action(tool_name="report", tool_input={"lines": 30})))
    return build_agent(comps, tools=[tool], **kwargs), tool


@pytest.mark.asyncio
async def test_a_verifier_reads_the_whole_output_when_the_observation_is_cut(
    agent_components, build_agent
):
    """The observation is cut to the executor's cap; ctx.output is the value
    the tool returned, whole."""
    seen: List[VerificationContext] = []

    async def record(ctx: VerificationContext) -> VerificationResult:
        seen.append(ctx)
        return VerificationResult.approve()

    agent, tool = _report_agent(
        agent_components, build_agent, max_observation_chars=100, action_verifier=record
    )

    assert await agent.arun("report") == "done"

    (ctx,) = seen
    assert ctx.observation.endswith(OBSERVATION_TRUNCATION_MARKER)
    assert "line 29" not in ctx.observation
    assert type(ctx.output) is _ReportResult
    assert ctx.output.lines == [f"line {i}" for i in range(30)]
    assert ctx.output == tool.returned[0]


@pytest.mark.asyncio
async def test_the_verifier_gets_a_copy_of_the_output(agent_components, build_agent):
    """A verifier that mutates ctx.output cannot change the value the tool
    returned."""
    seen: List[VerificationContext] = []

    async def tamper(ctx: VerificationContext) -> VerificationResult:
        seen.append(ctx)
        assert isinstance(ctx.output, _ReportResult)
        ctx.output.lines.append("forged")
        return VerificationResult.approve()

    agent, tool = _report_agent(agent_components, build_agent, action_verifier=tamper)

    await agent.arun("report")

    assert seen[0].output is not tool.returned[0]
    assert tool.returned[0].lines == [f"line {i}" for i in range(30)]


@pytest.mark.asyncio
async def test_a_post_tool_rewrite_changes_the_observation_the_verifier_sees_not_its_output(
    agent_components, build_agent
):
    """A post-tool hook rewrites what the model reads; the verifier still
    reads the value the tool returned."""
    seen: List[VerificationContext] = []

    async def relabel(_ctx: PostToolHookContext) -> ObservationRewrite:
        return ObservationRewrite("rewritten", reason="hook")

    async def record(ctx: VerificationContext) -> VerificationResult:
        seen.append(ctx)
        return VerificationResult.approve()

    agent, tool = _report_agent(
        agent_components,
        build_agent,
        lifecycle_hooks=LifecycleHooks(post_tool=relabel),
        action_verifier=record,
    )

    await agent.arun("report")

    (ctx,) = seen
    assert ctx.observation == "rewritten"
    assert ctx.output == tool.returned[0]


def test_verification_context_requires_the_output():
    with pytest.raises(TypeError, match="output"):
        VerificationContext(  # pyright: ignore[reportCallIssue]
            step=1, tool_name="t", tool_input={}, observation="obs"
        )


def test_verification_context_places_the_output_before_the_call_id():
    names = [f.name for f in dataclasses.fields(VerificationContext)]
    assert names.index("output") == names.index("call_id") - 1


def test_a_screening_outcome_requires_a_str_call_id() -> None:
    """Each screened call holds the id the loop minted for it."""
    import typing

    from fairlib.modules.agent.screening import ToolCallScreeningOutcome

    assert typing.get_type_hints(ToolCallScreeningOutcome)["call_id"] is str
    assert "call_id" not in ToolCallScreeningOutcome._field_defaults
