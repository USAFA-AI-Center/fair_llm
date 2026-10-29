# <NOT_REVIEWED>
"""SimpleAgent reads parse attempts and its loop guard from settings, refuses inexact counts, and can stop on a trip."""

from typing import List
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib.core.errors import (
    ConfigurationError,
    LoopGuardStoppedError,
    ToolInvocationError,
)
from fairlib.core.events import GuardType, LoopGuardTrippedEvent
from fairlib.core.message import Action, FinalAnswer, Message, Thought, ToolCallBatch


def _plans_then_final(comps, actions, final_text="done"):
    """Plan one ToolCallBatch per action, then a FinalAnswer."""
    iterator = iter(list(actions) + [FinalAnswer(text=final_text)])

    async def _aplan(history, current_request, **kwargs):
        plan = next(iterator)
        if isinstance(plan, FinalAnswer):
            return plan
        return ToolCallBatch(thought=Thought(text="thinking"), actions=(plan,))

    comps["planner"].aplan = AsyncMock(side_effect=_aplan)
    comps["planner"].format_turn_for_memory = MagicMock(
        side_effect=lambda step: Message(role="assistant", content=str(step))
    )


def test_max_parse_attempts_is_refused_unless_an_exact_int_of_at_least_1(
    real_memory_components, build_agent
):
    for value in ("2", True, 0, 2.0):
        with pytest.raises(ConfigurationError, match="max_parse_attempts"):
            build_agent(real_memory_components, max_parse_attempts=value)


def test_the_loop_guard_thresholds_are_refused_unless_exact_non_negative_ints(
    real_memory_components, build_agent
):
    for name in (
        "repeat_signature_threshold",
        "consecutive_error_threshold",
        "repeated_call_threshold",
    ):
        for value in ("3", True, -1, 3.0):
            with pytest.raises(ConfigurationError, match=name):
                build_agent(real_memory_components, **{name: value})


def test_unset_counts_read_the_agent_settings_section(
    real_memory_components, build_agent, restore_settings_singleton
):
    import fairlib.core.config as config_mod

    config_mod.settings.agent.max_parse_attempts = 4
    config_mod.settings.agent.loop_guard.repeat_signature_threshold = 5
    config_mod.settings.agent.loop_guard.consecutive_error_threshold = 6
    config_mod.settings.agent.loop_guard.repeated_call_threshold = 7
    agent = build_agent(real_memory_components)
    assert agent._max_parse_attempts == 4
    assert agent.repeat_signature_threshold == 5
    assert agent.consecutive_error_threshold == 6
    assert agent.repeated_call_threshold == 7
    explicit = build_agent(
        real_memory_components,
        max_parse_attempts=1,
        repeat_signature_threshold=0,
        consecutive_error_threshold=2,
        repeated_call_threshold=0,
    )
    assert explicit._max_parse_attempts == 1
    assert explicit.repeat_signature_threshold == 0
    assert explicit.consecutive_error_threshold == 2
    assert explicit.repeated_call_threshold == 0


@pytest.mark.asyncio
async def test_stop_on_trip_raises_after_the_event_with_the_partial_history(
    real_memory_components, build_agent, restore_settings_singleton
):
    import fairlib.core.config as config_mod

    config_mod.settings.agent.loop_guard.stop_on_trip = True

    # The repeat-signature guard stops before the repeated call is dispatched.
    # The repeated-call guard would stop the identical calls first.
    heard: List[object] = []
    agent = build_agent(
        real_memory_components,
        max_steps=8,
        repeat_signature_threshold=3,
        repeated_call_threshold=0,
    )
    agent.events.subscribe(LoopGuardTrippedEvent, heard.append)
    same = Action(tool_name="repeated", tool_input="x")
    _plans_then_final(real_memory_components, [same, same, same, same])
    executor = real_memory_components["tool_executor"]
    executor.aexecute = AsyncMock(return_value="obs")
    with pytest.raises(LoopGuardStoppedError) as caught:
        await agent.arun("hi")
    stopped = caught.value
    assert [e.guard_type for e in heard] == [GuardType.REPEAT_SIGNATURE]
    assert stopped.guard_type is GuardType.REPEAT_SIGNATURE
    assert (stopped.count, stopped.threshold, stopped.step) == (3, 3, 2)
    assert executor.aexecute.await_count == 2
    assert any(m.content == "hi" for m in stopped.partial_history)

    # The consecutive-error guard stops after the failing turn is committed.
    heard.clear()
    agent = build_agent(
        real_memory_components, max_steps=8, consecutive_error_threshold=2
    )
    agent.events.subscribe(LoopGuardTrippedEvent, heard.append)
    _plans_then_final(
        real_memory_components,
        [Action(tool_name="t", tool_input="a"), Action(tool_name="t", tool_input="b")],
    )
    real_memory_components["tool_executor"].aexecute = AsyncMock(
        side_effect=[
            ToolInvocationError("e1", tool_name="t"),
            ToolInvocationError("e2", tool_name="t"),
        ]
    )
    with pytest.raises(LoopGuardStoppedError) as caught:
        await agent.arun("again")
    stopped = caught.value
    assert [e.guard_type for e in heard] == [GuardType.CONSECUTIVE_ERROR]
    assert stopped.guard_type is GuardType.CONSECUTIVE_ERROR
    assert (stopped.count, stopped.threshold, stopped.step) == (2, 2, 1)
    assert any("e2" in m.content for m in stopped.partial_history)


@pytest.mark.asyncio
async def test_by_default_a_tripped_guard_does_not_stop_the_run(
    real_memory_components, build_agent
):
    heard: List[LoopGuardTrippedEvent] = []
    agent = build_agent(
        real_memory_components, max_steps=8, repeat_signature_threshold=3
    )
    agent.events.subscribe(LoopGuardTrippedEvent, heard.append)
    same = Action(tool_name="repeated", tool_input="x")
    _plans_then_final(real_memory_components, [same, same, same, same])
    real_memory_components["tool_executor"].aexecute = AsyncMock(return_value="obs")
    assert await agent.arun("hi") == "done"
    # Every repeat of the identical call with the identical result trips the
    # repeated-call guard; the third identical turn trips the signature guard.
    assert [(e.guard_type, e.step) for e in heard] == [
        (GuardType.REPEATED_CALL, 1),
        (GuardType.REPEAT_SIGNATURE, 2),
        (GuardType.REPEATED_CALL, 2),
        (GuardType.REPEATED_CALL, 3),
    ]
