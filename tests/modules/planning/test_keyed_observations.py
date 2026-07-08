"""Task 9.7 (#111): keyed tool_result observations, end to end below the MAL.

The optional call id threads Action -> ToolCallResult -> the planner's
format_observation_for_memory, and every observation Message carries the
structural OBSERVATION_MARKER_KEY so memory sanitation and the summarization
tail walk-back recognize it whatever role it uses. Text planners that never
set a call id are byte-unaffected.
"""

import pytest

from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import (
    OBSERVATION_MARKER_KEY,
    OBSERVATION_PREFIX,
    Action,
    Message,
)
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.memory.summarization import _is_observation, _sanitize_history
from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner


class _MinimalPlanner(AbstractPlanner):
    """Bare planner exposing only the interface defaults under test."""

    def plan(self, history, user_input):
        raise NotImplementedError

    async def aplan(self, history, user_input):
        raise NotImplementedError

    def format_turn_for_memory(self, step):
        raise NotImplementedError


class _EchoTool(AbstractTool):
    name = "echo_tool"
    description = "Echoes the input string."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        return TextResult(result=tool_input.input)


class _FailTool(AbstractTool):
    name = "fail_tool"
    description = "Always fails."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        raise RuntimeError("boom")


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    registry.register_tool(_FailTool())
    return registry


# --- Action / default construction -----------------------------------------


def test_action_call_id_defaults_none_and_positional_construction_holds():
    action = Action("echo_tool", "hi")
    assert action.call_id is None
    assert Action("echo_tool", "hi", call_id="abc").call_id == "abc"


# --- Interface default format ------------------------------------------------


def test_default_observation_shape_unchanged_and_marked():
    msg = _MinimalPlanner().format_observation_for_memory("echo_tool", "42")
    assert msg.role == "system"
    assert msg.content == f"{OBSERVATION_PREFIX}42"
    assert msg.tool_call_id is None
    assert msg.metadata[OBSERVATION_MARKER_KEY] is True


def test_default_observation_ignores_call_id_on_system_shape():
    # The default shape is role="system" text; tool_call_id is valid only on
    # a role="tool" message, so the default does NOT carry it (a native
    # planner override that emits role="tool" does). call_id is accepted for
    # signature uniformity across planners.
    msg = _MinimalPlanner().format_observation_for_memory(
        "echo_tool", "42", call_id="call_abc"
    )
    assert msg.role == "system"
    assert msg.tool_call_id is None
    assert msg.metadata[OBSERVATION_MARKER_KEY] is True


def test_multi_action_override_keeps_tag_and_marker_no_id_leak():
    planner = MultiActionReActPlanner(llm=None, tool_registry=_registry())
    msg = planner.format_observation_for_memory("echo_tool", "42", call_id="c1")
    assert msg.content == f"{OBSERVATION_PREFIX}[echo_tool] 42"
    assert msg.tool_call_id is None  # role="system" shape carries no call id
    assert msg.metadata[OBSERVATION_MARKER_KEY] is True


# --- Executor threading -------------------------------------------------------


@pytest.mark.asyncio
async def test_batch_threads_call_id_through_success_and_failure():
    executor = ToolExecutor(_registry())
    results = await executor.aexecute_batch(
        [
            Action("echo_tool", "hi", call_id="call_1"),
            Action("fail_tool", "x", call_id="call_2"),
            Action("echo_tool", "unkeyed"),
        ]
    )
    assert [r.call_id for r in results] == ["call_1", "call_2", None]
    assert [r.succeeded for r in results] == [True, False, True]


# --- Memory recognition --------------------------------------------------------


def _keyed_observation(text: str, call_id: str) -> Message:
    """The role="tool" shape a native planner emits, marker included."""
    return Message(
        role="tool",
        content=text,
        tool_call_id=call_id,
        metadata={OBSERVATION_MARKER_KEY: True},
    )


def test_is_observation_recognizes_marker_prefix_and_rejects_plain():
    assert _is_observation(_keyed_observation("42", "c1"))
    assert _is_observation(
        Message(role="system", content=f"{OBSERVATION_PREFIX}legacy stored")
    )
    assert not _is_observation(Message(role="system", content="just a note"))
    assert not _is_observation(Message(role="tool", content="unmarked tool msg"))


def test_sanitize_keeps_paired_keyed_observations_and_drops_orphans():
    paired = [
        Message(role="user", content="q"),
        Message(role="assistant", content="calling tools"),
        _keyed_observation("result 1", "c1"),
        _keyed_observation("result 2", "c2"),
    ]
    assert _sanitize_history(paired) == paired

    orphaned = [
        Message(role="user", content="q"),
        _keyed_observation("stray", "c9"),
        Message(role="assistant", content="reply"),
    ]
    cleaned = _sanitize_history(orphaned)
    assert all(not _is_observation(m) for m in cleaned)
    assert len(cleaned) == 2


def test_summarization_walk_back_covers_keyed_observations():
    # The keep-at-end boundary must walk back over a keyed observation run to
    # its assistant head, exactly as it does for the legacy system-text shape.
    from fairlib.modules.memory.summarization import SummarizingMemory

    memory = SummarizingMemory.__new__(SummarizingMemory)
    memory.history = [
        Message(role="system", content="[first]"),
        Message(role="user", content="q"),
        Message(role="assistant", content="calling tools"),
        _keyed_observation("result 1", "c1"),
        _keyed_observation("result 2", "c2"),
    ]
    memory.messages_to_keep_at_end = 2
    # Without the walk-back the boundary would land inside the observation
    # run (index 3); it must retreat to the assistant head (index 2).
    assert memory._verbatim_tail_start() == 2


def test_sanitize_mixed_legacy_and_keyed_history():
    # A session that upgrades mid-stream carries both shapes: legacy
    # role=system+prefix observations and new keyed role="tool" ones. Both
    # must be recognized so a paired run survives and an orphan is dropped.
    legacy = Message(role="system", content=f"{OBSERVATION_PREFIX}legacy result")
    mixed = [
        Message(role="user", content="q"),
        Message(role="assistant", content="calling tools"),
        legacy,
        _keyed_observation("keyed result", "c1"),
    ]
    assert _sanitize_history(mixed) == mixed

    orphan_mix = [
        Message(role="user", content="q"),
        legacy,
        _keyed_observation("stray keyed", "c2"),
        Message(role="assistant", content="reply"),
    ]
    cleaned = _sanitize_history(orphan_mix)
    assert all(not _is_observation(m) for m in cleaned)
    assert len(cleaned) == 2


def test_abc_default_batch_threads_call_id():
    # The AbstractToolExecutor default aexecute_batch must copy call_id, like
    # the concrete ToolExecutor - a custom executor that inherits the default
    # otherwise silently drops the round-trip id.
    import asyncio

    from fairlib.core.interfaces.executor import AbstractToolExecutor

    class _MinimalExecutor(AbstractToolExecutor):
        async def aexecute(self, tool_name, tool_input):
            return f"{tool_name}:{tool_input}"

    results = asyncio.run(
        _MinimalExecutor().aexecute_batch(
            [Action("t", "x", call_id="call_1"), Action("t", "y")]
        )
    )
    assert [r.call_id for r in results] == ["call_1", None]
