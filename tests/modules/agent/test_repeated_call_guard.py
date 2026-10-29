# <NOT_REVIEWED>
"""The repeated-call loop guard and the note it commits to the model's context.

A dispatched call whose tool, input and result equal an earlier call of the
same run trips GuardType.REPEATED_CALL at the threshold and at every later
repeat. While the run continues, each tripped turn ends with one correction
turn holding one fixed sentence per repeated call, after the turn's
observations. The tests drive a real SimpleAgent, a real ToolExecutor and
real memory with a planner that plays fixed steps.
"""

from pathlib import Path
from typing import List

import pytest

from fairlib.core.errors import LoopGuardStoppedError, ToolInvocationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import GuardType, LoopGuardTrippedEvent
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.action_verifier import (
    VerificationContext,
    VerificationResult,
)
from fairlib.core.interfaces.lifecycle_hooks import (
    CallableLifecycleHooks,
    HookResult,
    PostToolHookContext,
)
from fairlib.core.interfaces.llm import (
    AbstractChatModel,
    ModelCapabilities,
    ModelDescription,
)
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import (
    CORRECTION_MARKER_KEY,
    OBSERVATION_MARKER_KEY,
    Action,
    FinalAnswer,
    Message,
    Thought,
    ToolCallBatch,
    has_marker,
    tool_turn_violation,
)
from fairlib.core.tool_observations import repeated_call_note
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.builtin_tools.edit_file import EditFileTool
from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileTool
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory


def _sentence(tool_name: str) -> str:
    return (
        f"Your call to {tool_name} with this same input was already made earlier "
        "in this task, and it gave this same result."
    )


class _Model(AbstractChatModel):
    """Never called: the planner plays fixed steps."""

    def __init__(self, tool_results: bool = False) -> None:
        self._tool_results = tool_results

    def invoke(self, messages, **kwargs):
        return Message(role="assistant", content="")

    async def ainvoke(self, messages, **kwargs):
        return Message(role="assistant", content="")

    def stream(self, messages, **kwargs):
        yield Message(role="assistant", content="")

    async def astream(self, messages, **kwargs):
        yield Message(role="assistant", content="")

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=False,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=frozenset(GENERATION_OPTION_NAMES),
            tool_results=self._tool_results,
            max_stop_sequences=None,
            guaranteed_concurrent_calls=None,
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter="_Model", model_name="none", provider="test", adapter_kwargs={}
        )


class _StepsPlanner(AbstractPlanner):
    """Plays the given steps in order, then a final answer."""

    def __init__(self, steps) -> None:
        self._steps = list(steps) + [FinalAnswer(text="done")]

    def plan(self, history, user_input=None, **kwargs):
        return self._steps.pop(0)

    async def aplan(self, history, user_input=None, **kwargs):
        return self._steps.pop(0)

    def format_turn_for_memory(self, step) -> Message:
        if isinstance(step, FinalAnswer):
            return Message(role="assistant", content=f"final:{step.text}")
        names = ",".join(f"{a.tool_name}({a.tool_input})" for a in step.actions)
        return Message(role="assistant", content=f"calls:{names}")


class _NativeStepsPlanner(_StepsPlanner):
    """Stores each turn with tool_calls and each result as a keyed role "tool" turn."""

    def format_turn_for_memory(self, step) -> Message:
        if isinstance(step, FinalAnswer):
            return super().format_turn_for_memory(step)
        return Message(
            role="assistant",
            content=step.thought.text,
            tool_calls=[
                {
                    "id": action.call_id,
                    "type": "function",
                    "function": {
                        "name": action.tool_name,
                        "arguments": {"input": action.tool_input},
                    },
                }
                for action in step.actions
            ],
        )

    def format_observation_for_memory(self, tool_name, observation, call_id=None):
        return Message(
            role="tool",
            content=observation,
            tool_call_id=call_id,
            metadata={OBSERVATION_MARKER_KEY: True},
        )


class _LookupTool(AbstractTool):
    """Returns the same text for the same input."""

    name = "lookup"
    description = "Looks a key up."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        return TextResult(result=f"value of {tool_input.input}")


class _CounterTool(AbstractTool):
    """Returns a different text on every call, whatever the input."""

    name = "counter"
    description = "Counts its calls."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self) -> None:
        self.calls = 0

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        self.calls += 1
        return TextResult(result=f"call {self.calls}")


class _FailingTool(AbstractTool):
    """Refuses every call with the same text for the same input."""

    name = "failing"
    description = "Always refuses."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        raise ToolInvocationError(f"cannot do {tool_input.input}", tool_name=self.name)


def _turn(*actions: Action) -> ToolCallBatch:
    return ToolCallBatch(thought=Thought(text="t"), actions=tuple(actions))


def _call(tool_name: str, tool_input, call_id=None) -> Action:
    """A call; a str input is the one field of a StringInput tool."""
    if isinstance(tool_input, str):
        tool_input = {"input": tool_input}
    return Action(tool_name=tool_name, tool_input=tool_input, call_id=call_id)


def _registry(*tools: AbstractTool) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in tools or (_LookupTool(), _CounterTool(), _FailingTool()):
        registry.register_tool(tool)
    return registry


def _agent(steps, *, registry=None, planner_class=_StepsPlanner, llm=None, **kw):
    """An agent over the steps; the two sibling guards are off unless kw sets them."""
    kw.setdefault("repeat_signature_threshold", 0)
    kw.setdefault("consecutive_error_threshold", 0)
    return SimpleAgent(
        llm=llm or _Model(),
        planner=planner_class(steps),
        memory=WorkingMemory(),
        tool_executor=ToolExecutor(registry or _registry()),
        events=AgentEventBus(),
        max_steps=len(steps) + 2,
        **kw,
    )


def _trips(agent: SimpleAgent) -> List[LoopGuardTrippedEvent]:
    heard: List[LoopGuardTrippedEvent] = []
    agent.events.subscribe(LoopGuardTrippedEvent, heard.append)
    return heard


def _notes(history: List[Message]) -> List[Message]:
    return [m for m in history if has_marker(m, CORRECTION_MARKER_KEY)]


A = _call("lookup", "a")
B = _call("lookup", "b")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        ([A, A, A], [(1, 2), (2, 3)]),
        ([A, B, A, B, A], [(2, 2), (3, 2), (4, 3)]),
    ],
    ids=["consecutive", "interleaved"],
)
async def test_a_repeat_trips_and_so_does_every_later_repeat_with_its_count(
    steps, expected
):
    agent = _agent([_turn(c) for c in steps])
    heard = _trips(agent)
    assert await agent.arun("go") == "done"
    assert [(e.step, e.count) for e in heard] == expected
    assert {e.guard_type for e in heard} == {GuardType.REPEATED_CALL}
    assert {e.threshold for e in heard} == {2}


@pytest.mark.asyncio
async def test_a_same_input_call_with_a_different_result_does_not_trip():
    same = _call("counter", "x")
    agent = _agent([_turn(same), _turn(same), _turn(same)])
    heard = _trips(agent)
    assert await agent.arun("go") == "done"
    assert heard == []
    assert _notes(await agent.memory.aget_history()) == []


@pytest.mark.asyncio
async def test_a_re_run_after_a_change_trips_only_when_its_output_is_unchanged(
    tmp_path: Path,
):
    (tmp_path / "a.py").write_text("x = 1\ny = 2\n")
    registry = _registry(ReadFileTool(tmp_path), EditFileTool(tmp_path))
    read = _call("read_file", {"path": "a.py"})
    changed = _call(
        "edit_file", {"path": "a.py", "old_string": "x = 1", "new_string": "x = 3"}
    )
    agent = _agent([_turn(read), _turn(changed), _turn(read)], registry=registry)
    heard = _trips(agent)
    assert await agent.arun("go") == "done"
    assert heard == []

    # A second read with nothing changed in between gives the same result.
    agent = _agent([_turn(read), _turn(read)], registry=registry)
    heard = _trips(agent)
    assert await agent.arun("go") == "done"
    assert [(e.guard_type, e.step, e.count) for e in heard] == [
        (GuardType.REPEATED_CALL, 1, 2)
    ]


@pytest.mark.asyncio
async def test_each_trip_commits_one_marked_note_after_the_turn_observations():
    agent = _agent([_turn(A), _turn(B), _turn(A), _turn(A)])
    heard = _trips(agent)
    assert await agent.arun("go") == "done"
    history = await agent.memory.aget_history()
    assert [m.role for m in history] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
        "user",
        "assistant",
        "user",
        "user",
        "assistant",
    ]
    notes = _notes(history)
    assert [i for i, m in enumerate(history) if m in notes] == [7, 10]
    for note in notes:
        assert note.role == "user"
        assert note.content == _sentence("lookup")
        assert dict(note.metadata) == {CORRECTION_MARKER_KEY: True}
    # The note follows its turn's observation, and the observation is the
    # tool's own block, unchanged.
    assert has_marker(history[6], OBSERVATION_MARKER_KEY)
    assert "value of a" in history[6].content
    assert _sentence("lookup") not in history[6].content
    assert len(heard) == len(notes)


@pytest.mark.asyncio
async def test_no_note_below_the_threshold_or_with_the_threshold_at_zero():
    steps = [_turn(A), _turn(A)]
    for threshold in (3, 0):
        agent = _agent(steps, repeated_call_threshold=threshold)
        heard = _trips(agent)
        assert await agent.arun("go") == "done"
        assert heard == []
        assert _notes(await agent.memory.aget_history()) == []


@pytest.mark.asyncio
async def test_stop_on_trip_ends_the_run_at_the_first_repeat_with_no_note(
    restore_settings_singleton,
):
    import fairlib.core.config as config_mod

    config_mod.settings.agent.loop_guard.stop_on_trip = True
    agent = _agent([_turn(A), _turn(B), _turn(A), _turn(A)])
    heard = _trips(agent)
    with pytest.raises(LoopGuardStoppedError) as caught:
        await agent.arun("go")
    stopped = caught.value
    assert stopped.guard_type is GuardType.REPEATED_CALL
    assert (stopped.count, stopped.threshold, stopped.step) == (2, 2, 2)
    assert [(e.guard_type, e.count) for e in heard] == [(GuardType.REPEATED_CALL, 2)]
    history = stopped.partial_history
    assert _notes(history) == []
    # The repeated call ran and its turn is committed, so the history ends with it.
    assert [m.role for m in history] == ["user"] + ["assistant", "user"] * 3
    assert "value of a" in history[-1].content


def test_the_keyword_overrides_the_setting(restore_settings_singleton):
    import fairlib.core.config as config_mod

    config_mod.settings.agent.loop_guard.repeated_call_threshold = 5
    assert _agent([]).repeated_call_threshold == 5
    assert _agent([], repeated_call_threshold=0).repeated_call_threshold == 0
    assert _agent([], repeated_call_threshold=3).repeated_call_threshold == 3


def test_the_setting_defaults_to_two():
    from fairlib.core.config_schemas import LoopGuardSettings

    assert LoopGuardSettings().repeated_call_threshold == 2


@pytest.mark.asyncio
async def test_a_batch_turn_gets_one_note_with_one_sentence_per_repeated_call():
    fresh = _call("counter", "c")
    agent = _agent([_turn(A, B), _turn(B, fresh, A)])
    heard = _trips(agent)
    assert await agent.arun("go") == "done"
    history = await agent.memory.aget_history()
    (note,) = _notes(history)
    assert note.content == "\n".join([_sentence("lookup"), _sentence("lookup")])
    assert note.content == repeated_call_note(["lookup", "lookup"])
    # The note comes after all three observations of the turn.
    assert [m.role for m in history[4:9]] == [
        "assistant",
        "user",
        "user",
        "user",
        "user",
    ]
    assert [has_marker(m, OBSERVATION_MARKER_KEY) for m in history[5:8]] == [
        True,
        True,
        True,
    ]
    assert history[-2] is note
    assert [(e.step, e.count) for e in heard] == [(1, 2), (1, 2)]


@pytest.mark.asyncio
async def test_a_batch_note_names_each_repeated_tool_in_call_order():
    fail = _call("failing", "z")
    agent = _agent([_turn(fail, A), _turn(A, fail)])
    assert await agent.arun("go") == "done"
    (note,) = _notes(await agent.memory.aget_history())
    assert note.content == f"{_sentence('lookup')}\n{_sentence('failing')}"


@pytest.mark.asyncio
async def test_the_guards_trip_in_guard_type_order_on_one_turn():
    fail = _call("failing", "z")
    agent = _agent(
        [_turn(fail), _turn(fail)],
        repeat_signature_threshold=2,
        consecutive_error_threshold=2,
        repeated_call_threshold=2,
    )
    heard = _trips(agent)
    assert await agent.arun("go") == "done"
    assert [(e.guard_type, e.step) for e in heard] == [
        (GuardType.REPEAT_SIGNATURE, 1),
        (GuardType.CONSECUTIVE_ERROR, 1),
        (GuardType.REPEATED_CALL, 1),
    ]
    assert len(_notes(await agent.memory.aget_history())) == 1


@pytest.mark.asyncio
async def test_the_other_two_guards_commit_no_note():
    poll = _call("counter", "x")
    agent = _agent(
        [
            _turn(poll),
            _turn(poll),
            _turn(_call("failing", "1")),
            _turn(_call("failing", "2")),
        ],
        repeat_signature_threshold=2,
        consecutive_error_threshold=2,
    )
    heard = _trips(agent)
    assert await agent.arun("go") == "done"
    assert [e.guard_type for e in heard] == [
        GuardType.REPEAT_SIGNATURE,
        GuardType.CONSECUTIVE_ERROR,
    ]
    assert _notes(await agent.memory.aget_history()) == []


@pytest.mark.asyncio
async def test_the_post_tool_hook_and_the_verifier_see_the_tool_text_unchanged():
    seen_by_hook: List[str] = []
    seen_by_verifier: List[str] = []

    async def post_tool(context: PostToolHookContext) -> HookResult:
        seen_by_hook.append(context.observation)
        # A rewrite that differs on every call: the guard still compares the
        # tool's own text.
        return HookResult.modify_observation(
            f"{context.observation} (seen {len(seen_by_hook)})"
        )

    async def verifier(context: VerificationContext) -> VerificationResult:
        seen_by_verifier.append(context.observation)
        return VerificationResult.approve()

    agent = _agent(
        [_turn(A), _turn(A)],
        lifecycle_hooks=CallableLifecycleHooks(post_tool=post_tool),
        action_verifier=verifier,
    )
    heard = _trips(agent)
    assert await agent.arun("go") == "done"
    assert seen_by_hook == ["value of a", "value of a"]
    assert seen_by_verifier == ["value of a (seen 1)", "value of a (seen 2)"]
    assert [(e.guard_type, e.count) for e in heard] == [(GuardType.REPEATED_CALL, 2)]
    history = await agent.memory.aget_history()
    assert [n.content for n in _notes(history)] == [_sentence("lookup")]


@pytest.mark.asyncio
async def test_the_note_survives_a_session_save_and_load(tmp_path: Path):
    from fairlib.core.session import JsonSessionStore

    agent = _agent([_turn(A), _turn(A)])
    assert await agent.arun("go") == "done"
    store = JsonSessionStore(tmp_path)
    store.save_agent("s1", agent)
    restored = _agent([])
    store.restore_agent("s1", restored)
    history = await restored.memory.aget_history()
    assert history == await agent.memory.aget_history()
    (note,) = _notes(history)
    assert note.role == "user"
    assert note.content == _sentence("lookup")
    assert dict(note.metadata) == {CORRECTION_MARKER_KEY: True}


@pytest.mark.asyncio
async def test_the_summary_transcript_labels_the_note_a_correction():
    from fairlib.modules.memory.summarization import _transcript_label

    agent = _agent([_turn(A), _turn(A)])
    assert await agent.arun("go") == "done"
    (note,) = _notes(await agent.memory.aget_history())
    assert _transcript_label(note) == "correction"


@pytest.mark.asyncio
async def test_current_request_index_skips_the_note():
    agent = _agent([_turn(A), _turn(A)])
    assert await agent.arun("go") == "done"
    history = await agent.memory.aget_history()
    note_at = history.index(_notes(history)[0])
    request_at = AbstractMemory.current_request_index(history[: note_at + 1])
    assert request_at == 0
    assert history[request_at].content == "go"


@pytest.mark.asyncio
async def test_the_note_follows_native_tool_turns_without_breaking_them():
    agent = _agent(
        [_turn(_call("lookup", "a", "c1")), _turn(_call("lookup", "a", "c2"))],
        planner_class=_NativeStepsPlanner,
        llm=_Model(tool_results=True),
    )
    heard = _trips(agent)
    assert await agent.arun("go") == "done"
    history = await agent.memory.aget_history()
    assert [m.role for m in history] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "user",
        "assistant",
    ]
    assert history[5].content == _sentence("lookup")
    assert dict(history[5].metadata) == {CORRECTION_MARKER_KEY: True}
    assert tool_turn_violation(history) is None
    assert [(e.guard_type, e.count) for e in heard] == [(GuardType.REPEATED_CALL, 2)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_input",
    [
        {"path": "a.py", "old_string": "x = 2", "new_string": "x = 3"},
        {"path": "a.py", "old_string": "x = 1", "new_string": "x = 1"},
        {"path": "a.py", "old_string": "x = 1"},
    ],
    ids=["not-found", "no-op", "input-validation"],
)
async def test_a_refused_call_that_repeats_with_the_same_refusal_trips(
    tmp_path: Path, tool_input
):
    (tmp_path / "a.py").write_text("x = 1\n")
    registry = _registry(EditFileTool(tmp_path), ReadFileTool(tmp_path))
    refused = _call("edit_file", tool_input)
    read = _call("read_file", {"path": "a.py", "start_line": 1})
    agent = _agent([_turn(refused), _turn(read), _turn(refused)], registry=registry)
    heard = _trips(agent)
    assert await agent.arun("go") == "done"
    assert [(e.guard_type, e.step, e.count) for e in heard] == [
        (GuardType.REPEATED_CALL, 2, 2)
    ]
    history = await agent.memory.aget_history()
    (note,) = _notes(history)
    assert note.content == _sentence("edit_file")
    assert "Error in tool 'edit_file'" in history[history.index(note) - 1].content
    assert (tmp_path / "a.py").read_text() == "x = 1\n"


@pytest.mark.asyncio
async def test_a_call_whose_input_keys_come_in_another_order_is_the_same_input(
    tmp_path: Path,
):
    (tmp_path / "a.py").write_text("x = 1\n")
    registry = _registry(ReadFileTool(tmp_path))
    first = _call("read_file", {"path": "a.py", "start_line": 1})
    second = _call("read_file", {"start_line": 1, "path": "a.py"})
    agent = _agent([_turn(first), _turn(second)], registry=registry)
    heard = _trips(agent)
    assert await agent.arun("go") == "done"
    assert [(e.guard_type, e.count) for e in heard] == [(GuardType.REPEATED_CALL, 2)]


@pytest.mark.asyncio
async def test_a_vetoed_call_is_not_counted():
    from fairlib.core.interfaces.lifecycle_hooks import PreToolHookContext

    async def pre_tool(context: PreToolHookContext) -> HookResult:
        return HookResult.veto("not now")

    agent = _agent(
        [_turn(A), _turn(A)],
        lifecycle_hooks=CallableLifecycleHooks(pre_tool=pre_tool),
    )
    heard = _trips(agent)
    assert await agent.arun("go") == "done"
    assert heard == []
    assert _notes(await agent.memory.aget_history()) == []
