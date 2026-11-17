# tests/modules/agent/test_repeated_call_guard.py
"""The repeated-call loop guard and the note it commits to the model's context.

A call whose tool, input and result equal an earlier call of the same run
trips the guard at the threshold and at every later repeat. Every call the
model asked for counts, a refused one included, read as the model asked for it. While
the run continues, each tripped turn ends with one correction turn holding
one fixed sentence per repeated call, after the turn's observations. The
tests drive a real SimpleAgent, a real ToolExecutor and real memory with a
planner that plays fixed steps. The guard, with the loop's other counters,
lives on a frozen RunState the loop reads and replaces.
"""

import ast
import inspect
import json
import textwrap
from dataclasses import fields
from pathlib import Path
from typing import List

import pytest
from pydantic import BaseModel

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.authorization import Allow, Ask, AuthorizationRequest, Decision, Deny
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import PlannerParseError, ToolInvocationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import LoopGuardTrippedEvent, Verdict
from fairlib.core.file_session_store import FileSessionStore
from fairlib.core.interfaces.authorizer import Authorizer
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.lifecycle_hooks import (
    LifecycleHooks,
    ObservationRewrite,
    PostToolHookContext,
)
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Message,
    Provenance,
    TextBlock,
    Thought,
    ToolCallBatch,
    ToolCallBlock,
    current_request_index,
    observation_text,
    tool_turn_violation,
)
from fairlib.core.sandbox import JsonValue
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_log import SessionLog
from fairlib.core.session_records import NeedsInput, Pending, RunState
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_observations import repeated_call_note
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    ModelNeeds,
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
    VerificationContext,
    VerificationResult,
)
from fairlib.modules.action.tools.builtin_tools.edit_file import EditFileTool
from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileTool
from fairlib.modules.agent import simple_agent
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.fake_adapter import fake_capabilities


def _sentence(tool_name: str) -> str:
    return (
        f"Your call to {tool_name} with this same input was already made earlier "
        "in this task, and it gave this same result."
    )


class _StepsPlanner(AbstractPlanner):
    """Plays the given steps in order, then a final answer."""

    model_needs = ModelNeeds()

    def __init__(self, steps) -> None:
        self._steps = list(steps) + [FinalAnswer(text="done")]

    async def aplan(self, messages, request, *, step, generation_options):
        planned = self._steps.pop(0)
        if isinstance(planned, Exception):
            raise planned
        return planned

    def render_step(self, step) -> Message:
        if isinstance(step, FinalAnswer):
            return Message.assistant(f"final:{step.text}")
        names = ",".join(f"{a.tool_name}({a.tool_input})" for a in step.actions)
        return Message.assistant(f"calls:{names}")

    def render_observation(
        self, tool_name: str, observation: str, call_id: str | None = None
    ) -> Message:
        return Message.user(observation_text(tool_name, observation))


class _NativeStepsPlanner(_StepsPlanner):
    """Stores each turn with tool_calls and each result as a keyed role "tool" turn."""

    def render_step(self, step) -> Message:
        if isinstance(step, FinalAnswer):
            return super().render_step(step)
        return Message(
            role="assistant",
            content=(
                TextBlock(step.thought.text),
                *(
                    ToolCallBlock(
                        action.provider_call_id,
                        action.tool_name,
                        {"input": action.tool_input},
                    )
                    for action in step.actions
                ),
            ),
        )

    def render_observation(self, tool_name, observation, call_id=None):
        return Message.tool_result(call_id, observation)


class _LookupTool(AbstractTool):
    """Returns the same text for the same input."""

    name = "lookup"
    description = "Looks a key up."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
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

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        self.calls += 1
        return TextResult(result=f"call {self.calls}")


class _FailingTool(AbstractTool):
    """Refuses every call with the same text for the same input."""

    name = "failing"
    description = "Always refuses."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        raise ToolInvocationError(f"cannot do {tool_input.input}", tool_name=self.name)


def _turn(*actions: Action) -> ToolCallBatch:
    return ToolCallBatch(thought=Thought(text="t"), actions=tuple(actions))


def _call(tool_name: str, tool_input, provider_call_id=None) -> Action:
    """A call; a str input is the one field of a StringInput tool."""
    if isinstance(tool_input, str):
        tool_input = {"input": tool_input}
    return Action(
        tool_name=tool_name, tool_input=tool_input, provider_call_id=provider_call_id
    )


def _registry(*tools: AbstractTool) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in tools or (_LookupTool(), _CounterTool(), _FailingTool()):
        registry.register_tool(tool)
    return registry


def _agent(steps, *, registry=None, planner_class=_StepsPlanner, llm=None, **kw):
    """An agent over the steps, with real memory and a real executor."""
    return SimpleAgent(
        llm=llm or ChatModel(ScriptedAdapter([])),
        planner=planner_class(steps),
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
    return [m for m in history if m.provenance is Provenance.CORRECTION]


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
    assert {e.threshold for e in heard} == {2}


@pytest.mark.asyncio
async def test_a_same_input_call_with_a_different_result_does_not_trip():
    same = _call("counter", "x")
    agent = _agent([_turn(same), _turn(same), _turn(same)])
    heard = _trips(agent)
    assert await agent.arun("go") == "done"
    assert heard == []
    assert _notes(list(agent.transcript.messages)) == []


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
    assert [(e.step, e.count) for e in heard] == [(1, 2)]


@pytest.mark.asyncio
async def test_each_trip_commits_one_stamped_note_after_the_turn_observations():
    agent = _agent([_turn(A), _turn(B), _turn(A), _turn(A)])
    heard = _trips(agent)
    assert await agent.arun("go") == "done"
    history = list(agent.transcript.messages)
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
        assert note.text == _sentence("lookup")
        assert note.provenance is Provenance.CORRECTION
        assert note.metadata == {}
    # The note follows its turn's observation, and the observation is the
    # tool's own block, unchanged.
    assert history[6].provenance is Provenance.OBSERVATION
    assert "value of a" in history[6].text
    assert _sentence("lookup") not in history[6].text
    assert len(heard) == len(notes)


@pytest.mark.asyncio
async def test_no_note_below_the_threshold_or_with_the_threshold_at_zero():
    steps = [_turn(A), _turn(A)]
    for threshold in (3, 0):
        agent = _agent(steps, repeated_call_threshold=threshold)
        heard = _trips(agent)
        assert await agent.arun("go") == "done"
        assert heard == []
        assert _notes(list(agent.transcript.messages)) == []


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
    history = list(agent.transcript.messages)
    (note,) = _notes(history)
    assert note.text == "\n".join([_sentence("lookup"), _sentence("lookup")])
    assert note.text == repeated_call_note(["lookup", "lookup"])
    # The note comes after all three observations of the turn.
    assert [m.role for m in history[4:9]] == [
        "assistant",
        "user",
        "user",
        "user",
        "user",
    ]
    assert [m.provenance is Provenance.OBSERVATION for m in history[5:8]] == [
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
    (note,) = _notes(list(agent.transcript.messages))
    assert note.text == f"{_sentence('lookup')}\n{_sentence('failing')}"


@pytest.mark.asyncio
async def test_the_post_tool_hook_and_the_verifier_see_the_tool_text_unchanged():
    seen_by_hook: List[str] = []
    seen_by_verifier: List[str] = []

    async def post_tool(context: PostToolHookContext) -> ObservationRewrite:
        seen_by_hook.append(context.observation)
        # A rewrite that differs on every call: the guard still compares the
        # tool's own text.
        return ObservationRewrite(f"{context.observation} (seen {len(seen_by_hook)})")

    async def verifier(context: VerificationContext) -> VerificationResult:
        seen_by_verifier.append(context.observation)
        return VerificationResult.approve()

    agent = _agent(
        [_turn(A), _turn(A)],
        lifecycle_hooks=LifecycleHooks(post_tool=post_tool),
        action_verifier=verifier,
    )
    heard = _trips(agent)
    assert await agent.arun("go") == "done"
    assert seen_by_hook == ["value of a", "value of a"]
    assert seen_by_verifier == ["value of a (seen 1)", "value of a (seen 2)"]
    assert [e.count for e in heard] == [2]
    history = list(agent.transcript.messages)
    assert [n.text for n in _notes(history)] == [_sentence("lookup")]


@pytest.mark.asyncio
async def test_the_note_survives_a_log_reopened_on_a_store(tmp_path: Path):
    store = FileSessionStore(tmp_path)
    agent = _agent([_turn(A), _turn(A)])
    agent.session_log = await SessionLog.open(store, "s1")
    assert await agent.arun("go") == "done"
    restored = _agent([])
    restored.session_log = await SessionLog.open(store, "s1")
    history = list(restored.transcript.messages)
    assert history == list(agent.transcript.messages)
    (note,) = _notes(history)
    assert note.role == "user"
    assert note.text == _sentence("lookup")
    assert note.provenance is Provenance.CORRECTION
    assert note.metadata == {}


@pytest.mark.asyncio
async def test_the_summary_transcript_labels_the_note_a_correction():
    from fairlib.modules.memory.compactors import SummarizingCompactor
    from tests.fake_adapter import FakeAdapter

    agent = _agent([_turn(A), _turn(A)])
    assert await agent.arun("go") == "done"
    (note,) = _notes(list(agent.transcript.messages))
    summarizer = FakeAdapter("A summary.")
    compactor = SummarizingCompactor(
        ChatModel(summarizer), max_history_length=1, messages_to_keep_at_end=0
    )
    assert await compactor.compact(agent.transcript) is not None
    transcripts = [request.messages[-1].text for request in summarizer.requests]
    assert any(f"correction: {note.text}" in text for text in transcripts)


@pytest.mark.asyncio
async def test_current_request_index_skips_the_note():
    agent = _agent([_turn(A), _turn(A)])
    assert await agent.arun("go") == "done"
    history = list(agent.transcript.messages)
    note_at = history.index(_notes(history)[0])
    request_at = current_request_index(history[: note_at + 1])
    assert request_at == 0
    assert history[request_at].text == "go"


@pytest.mark.asyncio
async def test_the_note_follows_native_tool_turns_without_breaking_them():
    agent = _agent(
        [_turn(_call("lookup", "a", "c1")), _turn(_call("lookup", "a", "c2"))],
        planner_class=_NativeStepsPlanner,
        llm=ChatModel(
            ScriptedAdapter([], capabilities=fake_capabilities(tool_results=True))
        ),
    )
    heard = _trips(agent)
    assert await agent.arun("go") == "done"
    history = list(agent.transcript.messages)
    assert [m.role for m in history] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "user",
        "assistant",
    ]
    assert history[5].text == _sentence("lookup")
    assert history[5].provenance is Provenance.CORRECTION
    assert tool_turn_violation(history) is None
    assert [e.count for e in heard] == [2]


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
    assert [(e.step, e.count) for e in heard] == [(2, 2)]
    history = list(agent.transcript.messages)
    (note,) = _notes(history)
    assert note.text == _sentence("edit_file")
    # A tool's own refusal is a failure it reports; an input the schema
    # refuses is a refusal.
    head = (
        "Error in tool 'edit_file'"
        if "new_string" in tool_input
        else "The call to tool 'edit_file' was refused"
    )
    assert head in history[history.index(note) - 1].text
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
    assert [e.count for e in heard] == [2]


# Every call the model asked for counts, read as the model asked for it


class _Rewrites(Authorizer):
    """Runs every call of lookup with the input z, or denies every call when deny is set."""

    name = "rewrites"

    def __init__(self, deny: bool = False) -> None:
        self.deny = deny

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        if self.deny:
            return Deny("not this one")
        return Allow(arguments={"input": "z"})


class _Granted(_LookupTool):
    """A lookup a capability bag must grant."""

    required_capability = "lookup.read"


@pytest.mark.asyncio
async def test_a_denied_call_that_repeats_trips_and_earns_the_note():
    agent = _agent([_turn(A), _turn(A)])
    heard = _trips(agent)
    assert await agent.arun("go", authorizers=[_Rewrites(deny=True)]) == "done"
    assert [(e.step, e.count) for e in heard] == [(1, 2)]
    (note,) = _notes(list(agent.transcript.messages))
    assert note.text == _sentence("lookup")


@pytest.mark.asyncio
async def test_a_call_the_bag_denies_that_repeats_trips_and_earns_the_note():
    manager = SecurityManager(LocalWorkspace(), capability_bag=CapabilityBag())
    agent = SimpleAgent(
        llm=ChatModel(ScriptedAdapter([])),
        planner=_StepsPlanner([_turn(A), _turn(A)]),
        tool_executor=ToolExecutor(_registry(_Granted()), manager),
        events=AgentEventBus(),
        max_steps=4,
    )
    heard = _trips(agent)
    assert await agent.arun("go") == "done"
    assert [(e.step, e.count) for e in heard] == [(1, 2)]
    history = list(agent.transcript.messages)
    (note,) = _notes(history)
    assert note.text == _sentence("lookup")
    assert "not granted" in history[history.index(note) - 1].text


@pytest.mark.asyncio
async def test_an_input_that_is_not_json_data_that_repeats_trips_and_earns_the_note():
    not_json = _call("lookup", {"input": float("nan")})
    agent = _agent([_turn(not_json), _turn(not_json)])
    heard = _trips(agent)
    assert await agent.arun("go") == "done"
    assert [(e.step, e.count) for e in heard] == [(1, 2)]
    (note,) = _notes(list(agent.transcript.messages))
    assert note.text == _sentence("lookup")


@pytest.mark.asyncio
async def test_an_authorizers_rewrite_never_makes_two_different_calls_a_repeat():
    agent = _agent([_turn(A), _turn(B)])
    heard = _trips(agent)
    assert await agent.arun("go", authorizers=[_Rewrites()]) == "done"
    assert heard == []


@pytest.mark.asyncio
async def test_a_same_call_an_authorizer_rewrites_alike_still_repeats():
    agent = _agent([_turn(A), _turn(A)])
    heard = _trips(agent)
    assert await agent.arun("go", authorizers=[_Rewrites()]) == "done"
    assert [(e.step, e.count) for e in heard] == [(1, 2)]


def test_the_loop_keeps_every_counter_on_its_run_state():
    """A name that outlives a step and changes is the RunState or the request."""
    loop_fn = ast.parse(textwrap.dedent(inspect.getsource(SimpleAgent._arun_loop)))
    func = loop_fn.body[0]
    assert isinstance(func, ast.AsyncFunctionDef)
    steps = next(node for node in func.body if isinstance(node, ast.For))

    def bound(nodes) -> set:
        return {
            name.id
            for node in nodes
            for name in ast.walk(node)
            if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store)
        }

    before = bound(func.body[: func.body.index(steps)])
    params = {arg.arg for arg in func.args.args + func.args.kwonlyargs}
    assert before <= {"request", "hooks"}
    assert (before | params) & bound([steps]) == {"request", "state"}
    assert not [node for node in ast.walk(func) if isinstance(node, ast.AugAssign)]


class _Number(BaseModel):
    x: float


class _NumberTool(_LookupTool):
    name = "number"
    input_schema = _Number

    async def acall(self, tool_input, context) -> ToolOutput:
        return TextResult(result="seen")


class _FlakyOnceTool(_LookupTool):
    name = "flaky"

    def __init__(self) -> None:
        self.calls = 0

    async def acall(self, tool_input, context) -> ToolOutput:
        self.calls += 1
        if self.calls == 1:
            raise ToolInvocationError(
                "timed out", tool_name=self.name, kind=ToolInvocationError.Kind.TIMEOUT
            )
        return TextResult(result="ok")


class _KeptTool(_LookupTool):
    """An EXTERNAL call whose state between calls is how many times it ran."""

    name = "kept"
    side_effect = SideEffect.EXTERNAL
    runs = 0

    async def acall(self, tool_input, context) -> ToolOutput:
        self.runs += 1
        return TextResult(result="kept")

    async def run_state(self) -> JsonValue:
        return {"runs": self.runs}


class _AsksForLookup(Authorizer):
    name = "asks"

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        return Ask("May it look up?") if request.tool_name == "lookup" else Allow()


@pytest.mark.asyncio
async def test_every_field_the_loop_fills_survives_a_round_trip(monkeypatch):
    """1 and 1.0 give one guard digest; each state the loop builds reads back whole, the paused one too."""
    built: List[RunState] = []

    class _Recorded(RunState):
        def __post_init__(self) -> None:
            super().__post_init__()
            built.append(self)

    monkeypatch.setattr(simple_agent, "RunState", _Recorded)
    steps = [
        PlannerParseError("unreadable", raw_output="?"),
        _turn(_call("flaky", "x"), _call("number", {"x": 1})),
        _turn(_call("number", {"x": 1.0})),
        _turn(_call("kept", "k")),
        _turn(_call("lookup", "a")),
    ]
    registry = _registry(_FlakyOnceTool(), _NumberTool(), _KeptTool(), _LookupTool())
    agent = _agent(steps, registry=registry, max_tool_retries=1)
    agent.tool_executor.security_manager = SecurityManager(
        LocalWorkspace(), authorizers=[_AsksForLookup()]
    )
    heard = _trips(agent)

    async def _approves(text: str) -> Verdict:
        return Verdict.approve()

    answer = await agent.arun(
        "go",
        validator=_approves,
        max_retries=3,
        similarity_threshold=0.5,
        generation_options={"max_tokens": 64},
    )
    assert isinstance(answer, NeedsInput)
    assert [(e.step, e.count) for e in heard] == [(2, 2)]
    for state in list(built):
        assert type(state).from_dict(json.loads(json.dumps(state.to_dict()))) == state
    empty = RunState(run_id="r")
    filled = {
        item.name
        for item in fields(RunState)
        for state in built
        if getattr(state, item.name) != getattr(empty, item.name)
    }
    assert filled == {item.name for item in fields(RunState)}
    last = built[-1]
    pending = agent.session_log.records[-1]
    assert type(pending) is Pending and pending.run_state == last
    assert (last.tool_attempts, last.tool_successes, last.step) == (4, 4, 4)
    assert len(last.guard) == 4 and last.guard[1] == last.guard[2] != last.guard[0]
    assert (last.in_step, dict(last.retries)) == ((), {})
    assert (last.external_count, dict(last.tool_state)) == (1, {"kept": {"runs": 1}})
    assert (last.callables, last.authorizers) == (("validator",), ("asks",))
    assert [list(s.retries.values()) for s in built if s.retries][:1] == [[1]]
    in_step = next(s.in_step for s in built if s.in_step)
    assert [e["digest"] for e in in_step] == list(last.guard[:2])
    assert [(e["succeeded"], e["verification_failed"]) for e in in_step] == [
        (True, False),
        (True, False),
    ]
