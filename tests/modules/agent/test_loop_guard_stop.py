# <NOT_REVIEWED>
"""SimpleAgent reads parse attempts and its loop guard from settings, refuses inexact counts, and with stop_on_trip on ends the run at the first trip."""

from typing import List
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib.core.errors import ConfigurationError, LoopGuardStoppedError
from fairlib.core.events import LoopGuardTrippedEvent
from fairlib.core.message import (
    CORRECTION_MARKER_KEY,
    Action,
    FinalAnswer,
    Message,
    Thought,
    ToolCallBatch,
    has_marker,
)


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


def test_the_repeated_call_threshold_is_refused_unless_an_exact_non_negative_int(
    real_memory_components, build_agent
):
    for value in ("3", True, -1, 3.0):
        with pytest.raises(ConfigurationError, match="repeated_call_threshold"):
            build_agent(real_memory_components, repeated_call_threshold=value)


def test_a_repeated_call_threshold_of_1_is_refused_since_one_call_is_no_repeat(
    real_memory_components, build_agent
):
    with pytest.raises(ConfigurationError, match="one call is not a repeat"):
        build_agent(real_memory_components, repeated_call_threshold=1)
    agent = build_agent(real_memory_components, repeated_call_threshold=2)
    assert agent.repeated_call_threshold == 2


def test_unset_counts_read_the_agent_settings_section(
    real_memory_components, build_agent, restore_settings_singleton
):
    import fairlib.core.config as config_mod

    config_mod.settings.agent.max_parse_attempts = 4
    config_mod.settings.agent.loop_guard.repeated_call_threshold = 7
    agent = build_agent(real_memory_components)
    assert agent._max_parse_attempts == 4
    assert agent.repeated_call_threshold == 7
    explicit = build_agent(
        real_memory_components,
        max_parse_attempts=1,
        repeated_call_threshold=0,
    )
    assert explicit._max_parse_attempts == 1
    assert explicit.repeated_call_threshold == 0


@pytest.mark.asyncio
async def test_stop_on_trip_ends_the_run_at_the_first_repeat_with_no_note(
    real_memory_components, build_agent, restore_settings_singleton
):
    import fairlib.core.config as config_mod

    config_mod.settings.agent.loop_guard.stop_on_trip = True
    heard: List[LoopGuardTrippedEvent] = []
    agent = build_agent(real_memory_components, max_steps=8)
    agent.events.subscribe(LoopGuardTrippedEvent, heard.append)
    a = Action(tool_name="lookup", tool_input="a")
    b = Action(tool_name="lookup", tool_input="b")
    _plans_then_final(real_memory_components, [a, b, a, a])
    real_memory_components["tool_executor"].aexecute = AsyncMock(
        side_effect=lambda tool_name, tool_input: f"value of {tool_input}"
    )
    with pytest.raises(LoopGuardStoppedError) as caught:
        await agent.arun("go")
    stopped = caught.value
    assert str(stopped) == (
        "Agent stopped at step 2: the repeated-call loop guard tripped because "
        "a call was made 2 times with the same tool, input and result, and "
        "agent.loop_guard.stop_on_trip is on."
    )
    assert (stopped.threshold, stopped.step) == (2, 2)
    assert [(e.step, e.count, e.threshold) for e in heard] == [(2, 2, 2)]
    history = stopped.partial_history
    assert [m for m in history if has_marker(m, CORRECTION_MARKER_KEY)] == []
    # The repeated call ran and its turn is committed, so the history ends with it.
    assert [m.role for m in history] == ["user"] + ["assistant", "user"] * 3
    assert "value of a" in history[-1].content
