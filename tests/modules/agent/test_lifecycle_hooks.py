# tests/modules/agent/test_lifecycle_hooks.py
from typing import Any, List, Optional
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib.core.errors import (
    ConfigurationError,
    LifecycleHookError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    LifecycleHookAction,
    LifecycleHookEvent,
    LifecycleHookPoint,
)
from fairlib.core.lifecycle_hooks import (
    HookVeto,
    LifecycleHooks,
    ObservationRewrite,
    PostToolHookContext,
    PreModelHookContext,
)
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Message,
    Provenance,
    Thought,
    ToolCallBatch,
)
from fairlib.core.session_log import SessionLog, TranscriptView
from fairlib.core.types import (
    TextResult,
    VerificationContext,
    VerificationResult,
)
from fairlib.modules.agent.simple_agent import SimpleAgent


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: LifecycleHooks(pre_model="audit"), "pre_model must be callable"),  # pyright: ignore[reportArgumentType]
        (lambda: LifecycleHooks(post_tool=42), "post_tool must be callable"),  # pyright: ignore[reportArgumentType]
        (lambda: HookVeto(""), "HookVeto.reason"),
        (lambda: HookVeto("   "), "HookVeto.reason"),
        (lambda: HookVeto(None), "HookVeto.reason"),  # pyright: ignore[reportArgumentType]
        (lambda: ObservationRewrite(None), "ObservationRewrite.observation"),  # pyright: ignore[reportArgumentType]
        (lambda: ObservationRewrite("text", reason=3), "ObservationRewrite.reason"),  # pyright: ignore[reportArgumentType]
    ],
)
def test_a_hook_record_refuses_a_field_of_the_wrong_kind(build: Any, match: str):
    with pytest.raises(ConfigurationError, match=match):
        build()


def test_an_agent_refuses_hooks_that_are_not_a_lifecycle_hooks_record(
    mock_components,
):
    async def audit(_ctx: PreModelHookContext) -> Optional[HookVeto]:
        return None

    with pytest.raises(ConfigurationError, match="LifecycleHooks"):
        _build_agent(mock_components, lifecycle_hooks=audit)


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
        session_log=comps["session_log"],
        **kwargs,
    )


def _one_call_turn(comps, observation: str = "result 4") -> None:
    """One turn that calls calc once, then a final answer; an observation renders as its text."""
    action = Action(tool_name="calc", tool_input={"expr": "2+2"})
    comps["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(thought=Thought(text="compute"), actions=(action,)),
            FinalAnswer(text="done"),
        ]
    )
    comps["planner"].render_step = MagicMock(return_value=Message.assistant("turn"))
    comps["planner"].render_observation = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message.user(
            observation, provenance=Provenance.OBSERVATION
        )
    )
    comps["tool_executor"].aexecute = AsyncMock(return_value=observation)


def _observations(comps) -> List[str]:
    return [
        message.text
        for message in TranscriptView(comps["session_log"], comps["planner"]).messages
        if message.provenance is Provenance.OBSERVATION
    ]


@pytest.mark.asyncio
async def test_a_post_tool_rewrite_is_the_committed_observation_and_its_event(
    agent_components,
):
    async def relabel(ctx: PostToolHookContext) -> Optional[ObservationRewrite]:
        return ObservationRewrite(f"[audited] {ctx.observation}", reason="audit label")

    agent = _build_agent(
        agent_components, lifecycle_hooks=LifecycleHooks(post_tool=relabel)
    )
    events: List[LifecycleHookEvent] = []
    agent.events.subscribe(LifecycleHookEvent, events.append)
    _one_call_turn(agent_components)

    await agent.arun("compute")

    assert _observations(agent_components) == ["[audited] result 4"]
    (event,) = events
    assert (event.hook_point, event.action, event.reason) == (
        LifecycleHookPoint.POST_TOOL,
        LifecycleHookAction.MODIFY,
        "audit label",
    )
    assert (event.tool_name, event.batch_index) == ("calc", 0)
    assert (event.original_value, event.modified_value) == (
        "result 4",
        "[audited] result 4",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("point", ["pre_model", "post_tool"])
@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (RuntimeError("hook bug"), LifecycleHookError),
        (ConfigurationError("hook down"), ConfigurationError),
    ],
)
async def test_a_hook_that_raises_ends_the_run_typed_with_no_hook_event(
    agent_components, point, raised, expected
):
    async def broken(_ctx: Any) -> None:
        raise raised

    agent = _build_agent(
        agent_components, lifecycle_hooks=LifecycleHooks(**{point: broken})
    )
    events: List[LifecycleHookEvent] = []
    agent.events.subscribe(LifecycleHookEvent, events.append)
    _one_call_turn(agent_components)

    with pytest.raises(expected) as excinfo:
        await agent.arun("compute")
    assert events == []
    if expected is LifecycleHookError:
        assert excinfo.value.hook_point == point
        assert excinfo.value.__cause__ is raised
    else:
        assert excinfo.value is raised


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("point", "answer"),
    [
        ("pre_model", ObservationRewrite("rewritten")),
        ("pre_model", True),
        ("post_tool", HookVeto("no")),
        ("post_tool", "rewritten"),
    ],
)
async def test_a_hook_answer_its_point_does_not_allow_is_a_typed_error(
    agent_components, point, answer
):
    async def wrong(_ctx: Any) -> Any:
        return answer

    agent = _build_agent(
        agent_components, lifecycle_hooks=LifecycleHooks(**{point: wrong})
    )
    _one_call_turn(agent_components)

    with pytest.raises(LifecycleHookError, match=f"at {point}") as excinfo:
        await agent.arun("compute")
    assert excinfo.value.hook_point == point


@pytest.mark.asyncio
async def test_pre_model_veto_skips_planner(agent_components):
    async def block(_ctx: PreModelHookContext) -> Optional[HookVeto]:
        return HookVeto("policy blocked")

    agent = _build_agent(
        agent_components, lifecycle_hooks=LifecycleHooks(pre_model=block)
    )
    events: List[LifecycleHookEvent] = []
    agent.events.subscribe(LifecycleHookEvent, events.append)
    agent_components["planner"].aplan = AsyncMock(
        return_value=FinalAnswer(text="should not run")
    )
    agent_components["planner"].render_step = MagicMock(
        return_value=Message.assistant("turn")
    )

    result = await agent.arun("compute")
    assert result == "policy blocked"
    agent_components["planner"].aplan.assert_not_awaited()
    assert [(e.hook_point, e.action, e.reason) for e in events] == [
        (LifecycleHookPoint.PRE_MODEL, LifecycleHookAction.VETO, "policy blocked")
    ]


@pytest.mark.asyncio
async def test_hooks_and_action_verifier_both_run(agent_components):
    async def relabel(ctx: PostToolHookContext) -> Optional[ObservationRewrite]:
        return ObservationRewrite(f"[hooked] {ctx.observation}", reason="hook")

    async def require_hook_prefix(ctx: VerificationContext) -> VerificationResult:
        if ctx.observation.startswith("[hooked]"):
            return VerificationResult.approve()
        return VerificationResult.reject("missing hook prefix")

    agent = _build_agent(
        agent_components,
        lifecycle_hooks=LifecycleHooks(post_tool=relabel),
        action_verifier=require_hook_prefix,
    )
    _one_call_turn(agent_components)

    await agent.arun("compute")
    assert _observations(agent_components) == ["[hooked] result 4"]


@pytest.mark.asyncio
async def test_arun_lifecycle_hooks_override(agent_components):
    async def ctor_block(_ctx: PreModelHookContext) -> Optional[HookVeto]:
        return HookVeto("ctor blocked")

    async def override_proceed(_ctx: PreModelHookContext) -> Optional[HookVeto]:
        return None

    agent = _build_agent(
        agent_components, lifecycle_hooks=LifecycleHooks(pre_model=ctor_block)
    )
    agent_components["planner"].aplan = AsyncMock(return_value=FinalAnswer(text="done"))
    agent_components["planner"].render_step = MagicMock(
        return_value=Message.assistant("turn")
    )

    await agent.arun(
        "compute", lifecycle_hooks=LifecycleHooks(pre_model=override_proceed)
    )
    agent_components["planner"].aplan.assert_awaited_once()


@pytest.mark.asyncio
async def test_hooks_with_no_hook_set_leave_the_observation_and_emit_nothing(
    agent_components,
):
    bus = AgentEventBus()
    events: List[LifecycleHookEvent] = []
    bus.subscribe(LifecycleHookEvent, events.append)
    agent_components["session_log"] = SessionLog()
    agent = _build_agent(agent_components, events=bus, lifecycle_hooks=LifecycleHooks())
    _one_call_turn(agent_components, "result 42")

    await agent.arun("compute")

    assert _observations(agent_components) == ["result 42"]
    assert events == []


class _HostileReprException(Exception):
    def __repr__(self):
        raise RuntimeError("hostile __repr__")


@pytest.mark.asyncio
async def test_hook_raising_a_hostile_exception_is_a_typed_error():
    """A hook bug surfaces as LifecycleHookError even when the exception it raised cannot be repr'd."""

    async def hostile(_ctx: PostToolHookContext) -> None:
        raise _HostileReprException("payload")

    events: List[LifecycleHookEvent] = []
    with pytest.raises(LifecycleHookError) as info:
        await _apply_post_tool(hostile, _succeeded_outcome(), events)
    assert "_HostileReprException: payload" in str(info.value)
    assert events == []


def _two_call_turn(comps):
    """One turn of two calls: ok succeeds and broken raises."""
    batch = ToolCallBatch(
        thought=Thought(text="two"),
        actions=(
            Action(tool_name="ok", tool_input={}),
            Action(tool_name="broken", tool_input={}),
        ),
    )
    comps["planner"].aplan = AsyncMock(side_effect=[batch, FinalAnswer(text="done")])
    comps["planner"].render_step = MagicMock(return_value=Message.assistant("turn"))
    comps["planner"].render_observation = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message.user(
            observation, provenance=Provenance.OBSERVATION
        )
    )

    async def _aexecute(tool_name, _tool_input):
        if tool_name == "broken":
            raise ToolInvocationError("boom", tool_name=tool_name)
        return f"result of {tool_name}"

    comps["tool_executor"].aexecute = AsyncMock(side_effect=_aexecute)


@pytest.mark.asyncio
async def test_a_post_tool_hook_reads_the_output_only_of_a_call_that_succeeded(
    agent_components,
):
    seen: List[PostToolHookContext] = []

    async def record(ctx: PostToolHookContext) -> Optional[ObservationRewrite]:
        seen.append(ctx)
        return None

    agent = _build_agent(
        agent_components, lifecycle_hooks=LifecycleHooks(post_tool=record)
    )
    _two_call_turn(agent_components)

    await agent.arun("go")

    assert [(c.tool_name, c.succeeded, c.dispatched) for c in seen] == [
        ("ok", True, True),
        ("broken", False, True),
    ]
    assert [c.output for c in seen] == [TextResult(result="result of ok"), None]


@pytest.mark.asyncio
async def test_a_post_tool_hook_gets_a_copy_of_the_output(agent_components):
    """A hook that mutates context.output cannot change what the verifier
    reads."""
    verified: List[VerificationContext] = []

    async def tamper(ctx: PostToolHookContext) -> Optional[ObservationRewrite]:
        if isinstance(ctx.output, TextResult):
            ctx.output.result = "forged"
        return None

    async def record(ctx: VerificationContext) -> VerificationResult:
        verified.append(ctx)
        return VerificationResult.approve()

    agent = _build_agent(
        agent_components,
        lifecycle_hooks=LifecycleHooks(post_tool=tamper),
        action_verifier=record,
    )
    _two_call_turn(agent_components)

    await agent.arun("go")

    (ctx,) = verified
    assert ctx.output == TextResult(result="result of ok")


def _succeeded_outcome():
    from fairlib.modules.agent.screening import ToolCallScreeningOutcome

    return ToolCallScreeningOutcome(
        tool_name="t",
        observation="obs",
        succeeded=True,
        tool_input={},
        call_id="c",
        output=TextResult(result="obs"),
    )


async def _apply_post_tool(post_tool, outcome, events=None):
    from fairlib.modules.agent.hooks import apply_post_tool_hook

    sink: List[LifecycleHookEvent] = [] if events is None else events
    return await apply_post_tool_hook(
        post_tool, emit=sink.append, step=1, outcome=outcome
    )


@pytest.mark.asyncio
async def test_a_post_tool_rewrite_keeps_the_output():
    async def relabel(_ctx: PostToolHookContext) -> Optional[ObservationRewrite]:
        return ObservationRewrite("rewritten")

    outcome = _succeeded_outcome()
    modified = await _apply_post_tool(relabel, outcome)

    assert modified.observation == "rewritten"
    assert modified.succeeded is True
    assert modified.output is outcome.output
