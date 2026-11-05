# <NOT_REVIEWED>
"""Keyed tool_result observations, end to end below the MAL.

The optional call id threads Action -> ToolCallResult -> the planner's
format_observation_for_memory, and the agent stamps every observation Message
with Provenance.OBSERVATION so memory sanitation and the summarization
tail walk-back recognize it whatever role it uses. Text planners that never
set a call id are byte-unaffected.
"""

from dataclasses import replace

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import (
    Action,
    Message,
    Provenance,
    TextBlock,
    ToolCallBlock,
    observation_text,
)
from fairlib.core.session_log import TranscriptView, _readable
from fairlib.core.session_records import Commit
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    ReplyFormat,
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.memory.compactors import SummarizingCompactor
from fairlib.modules.planning.react_planner import ReActPlanner
from tests.dispatching import dispatch_batch
from tests.fake_adapter import FakeAdapter, result_block


class _MinimalPlanner(AbstractPlanner):
    """Bare planner exposing only the interface defaults under test."""

    def plan(self, history, user_input):
        raise NotImplementedError

    async def aplan(self, history, user_input, **kwargs):
        raise NotImplementedError

    def format_turn_for_memory(self, step):
        raise NotImplementedError


class _EchoTool(AbstractTool):
    name = "echo_tool"
    description = "Echoes the input string."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=tool_input.input)


class _FailTool(AbstractTool):
    name = "fail_tool"
    description = "Always fails."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        raise RuntimeError("boom")


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    registry.register_tool(_FailTool())
    return registry


# --- Action / default construction -----------------------------------------


def test_action_call_id_defaults_none_and_positional_construction_holds():
    action = Action("echo_tool", {"input": "hi"})
    assert action.call_id is None
    assert Action("echo_tool", {"input": "hi"}, call_id="abc").call_id == "abc"


# --- Interface default format ------------------------------------------------


def test_default_observation_is_a_user_turn_with_nothing_to_write():
    msg = _MinimalPlanner().format_observation_for_memory("echo_tool", "42")
    assert msg.role == "user"
    assert msg.text == '<observation tool="echo_tool">\n42\n</observation>'
    assert msg.text == observation_text("echo_tool", "42")
    assert result_block(msg) is None
    assert msg.provenance is None


def test_default_observation_ignores_call_id_on_the_user_shape():
    # The default shape is role="user" text; tool_call_id is valid only on
    # a role="tool" message, so the default does NOT carry it (a native
    # planner override that emits role="tool" does). call_id is accepted for
    # signature uniformity across planners.
    msg = _MinimalPlanner().format_observation_for_memory(
        "echo_tool", "42", call_id="call_abc"
    )
    assert msg.role == "user"
    assert result_block(msg) is None
    assert msg.provenance is None


def test_a_batch_planner_takes_the_same_block_and_no_id():
    planner = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])),
        tool_registry=_registry(),
        max_actions_per_turn=16,
    )
    msg = planner.format_observation_for_memory("echo_tool", "42", call_id="c1")
    assert msg.text == observation_text("echo_tool", "42")
    assert msg.role == "user"
    assert result_block(msg) is None  # the user-role shape carries no call id
    assert msg.provenance is None


@pytest.mark.parametrize(
    "reply_format", [ReplyFormat.JSON_ACTION, ReplyFormat.KEY_VALUE], ids=str
)
def test_a_one_action_planner_takes_the_interface_observation(reply_format):
    planner = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])),
        tool_registry=_registry(),
        reply_format=reply_format,
    )
    msg = planner.format_observation_for_memory("echo_tool", "42", call_id="c1")
    expected = _MinimalPlanner().format_observation_for_memory(
        "echo_tool", "42", call_id="c1"
    )
    assert msg.text == observation_text("echo_tool", "42")
    assert (msg.role, msg.text, msg.metadata) == (
        expected.role,
        expected.text,
        expected.metadata,
    )
    assert result_block(msg) is None


# --- Executor threading -------------------------------------------------------


@pytest.mark.asyncio
async def test_batch_threads_call_id_through_success_and_failure():
    executor = ToolExecutor(_registry())
    results = await dispatch_batch(
        executor,
        [
            Action("echo_tool", {"input": "hi"}, call_id="call_1"),
            Action("fail_tool", {"input": "x"}, call_id="call_2"),
            Action("echo_tool", {"input": "unkeyed"}),
        ],
    )
    assert [r.call_id for r in results][:2] == ["call_1", "call_2"]
    minted = results[2].call_id
    assert type(minted) is str and minted not in ("call_1", "call_2")
    assert [r.succeeded for r in results] == [True, False, True]


# --- Memory recognition --------------------------------------------------------


def _calling(*call_ids: str) -> Message:
    """An assistant turn holding a call of each id, which keyed results answer."""
    calls = tuple(ToolCallBlock(call_id, "echo_tool", {}) for call_id in call_ids)
    return Message("assistant", (TextBlock("calling tools"), *calls))


def _keyed_observation(text: str, call_id: str) -> Message:
    """The role="tool" shape a native planner emits, as the agent commits it."""
    return replace(
        Message.tool_result(call_id, text), provenance=Provenance.OBSERVATION
    )


@pytest.mark.asyncio
async def test_the_summary_transcript_labels_by_the_provenance_only():
    """Only a stamped observation reads "observation"; any other reads its role."""
    memory = WorkingMemory()
    for message in (
        Message.user("q"),
        _calling("c1"),
        _keyed_observation("42", "c1"),
        Message.system(observation_text("echo_tool", "legacy stored")),
        Message.system("just a note"),
        Message.assistant("reply"),
        Message.user("next"),
    ):
        memory.add_message(message)
    summarizer = FakeAdapter("A summary.")
    compactor = SummarizingCompactor(
        ChatModel(summarizer), max_history_length=1, messages_to_keep_at_end=0
    )
    assert await compactor.compact(TranscriptView(memory.session_log)) is not None
    (request,) = summarizer.requests
    lines = request.messages[-1].text.splitlines()
    assert "observation: 42" in lines
    assert '<observation tool="echo_tool">' in lines[lines.index("observation: 42") + 1]
    assert lines[lines.index("observation: 42") + 1].startswith("system: ")
    assert "system: just a note" in lines
    assert [line for line in lines if line.startswith("observation: ")] == [
        "observation: 42"
    ]


def test_sanitize_keeps_paired_keyed_observations_and_drops_orphans():
    paired = [
        Message.user("q"),
        _calling("c1", "c2"),
        _keyed_observation("result 1", "c1"),
        _keyed_observation("result 2", "c2"),
    ]
    assert _readable(paired) == paired

    orphaned = [
        Message.user("q"),
        _keyed_observation("stray", "c9"),
        Message.assistant("reply"),
    ]
    cleaned = _readable(orphaned)
    assert all(m.provenance is not Provenance.OBSERVATION for m in cleaned)
    assert len(cleaned) == 2


@pytest.mark.asyncio
async def test_summarization_walk_back_covers_keyed_observations():
    # The kept tail takes a keyed observation run whole with its assistant
    # head, exactly as it does for the user-role text shape.
    from fairlib.modules.memory.summarization import SummarizingMemory

    memory = SummarizingMemory(
        ChatModel(FakeAdapter("A summary.")),
        max_history_length=6,
        messages_to_keep_at_end=2,
    )
    calling = _calling("c1", "c2")
    first = _keyed_observation("result 1", "c1")
    second = _keyed_observation("result 2", "c2")
    earlier = [Commit("step", Message.system("[first]"))]
    for turn in range(3):
        earlier += [
            Commit("user", Message.user(f"old {turn}")),
            Commit("step", Message.assistant(f"answer {turn}")),
        ]
    await memory.session_log.append(
        [
            *earlier,
            Commit("user", Message.user("q")),
            Commit("step", calling, call_ids=("c1", "c2")),
            Commit("observation", first, call_ids=("c1",)),
            Commit("observation", second, call_ids=("c2",)),
        ]
    )
    assert len(memory.history) == 11
    history = await memory.aget_history()
    # The boundary two messages from the end falls inside the observation
    # run; the tail keeps the run whole from its assistant head.
    assert history[-3:] == [calling, first, second]
    assert len(history) < 11


def test_sanitize_mixed_text_and_keyed_history():
    # A history may carry both stamped shapes: user-role text observations
    # and keyed role="tool" ones. Both are recognized by the provenance, so a
    # paired run survives and an orphan is dropped.
    legacy = Message.user(
        observation_text("echo_tool", "text result"),
        provenance=Provenance.OBSERVATION,
    )
    mixed = [
        Message.user("q"),
        _calling("c1"),
        legacy,
        _keyed_observation("keyed result", "c1"),
    ]
    assert _readable(mixed) == mixed

    orphan_mix = [
        Message.user("q"),
        legacy,
        _keyed_observation("stray keyed", "c2"),
        Message.assistant("reply"),
    ]
    cleaned = _readable(orphan_mix)
    assert all(m.provenance is not Provenance.OBSERVATION for m in cleaned)
    assert len(cleaned) == 2
