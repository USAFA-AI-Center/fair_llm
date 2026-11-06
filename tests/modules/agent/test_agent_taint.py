# <NOT_REVIEWED>
"""The agent folds the taint of the view it plans from, commits each turn with its own, and passes it to every dispatch."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.authorization import Allow, AuthorizationRequest, Decision, Deny
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import PlannerParseError, ToolInvocationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import Verdict
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.authorizer import Authorizer
from fairlib.core.interfaces.lifecycle_hooks import (
    CallableLifecycleHooks,
    HookResult,
    PreToolHookContext,
)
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
from fairlib.core.sandbox import IsolationLevel
from fairlib.core.session_records import Commit, Range
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    ModelNeeds,
    SideEffect,
    StringInput,
    Taint,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.action.tools.builtin_tools.edit_file import EditFileTool
from fairlib.modules.action.tools.builtin_tools.safe_calculator import (
    SafeCalculatorTool,
)
from fairlib.modules.action.tools.builtin_tools.write_file import WriteFileTool
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.memory.compactors import WindowCompactor
from tests.modules.planning.scripted_model import reply_model

PATIENCE = 5.0


class _Silent(AbstractTool):
    """Declares no output_taint and records the taint of each call it runs under."""

    name = "silent"
    description = "Echoes its input."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self) -> None:
        self.taints: List[Taint] = []

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        self.taints.append(context.taint)
        return TextResult(result=tool_input.input)


class _Clean(_Silent):
    """Declares CLEAN: its result is only its input."""

    name = "clean"
    output_taint = Taint.CLEAN


class _FailsOnce(_Clean):
    """Fails retryably on its first call, then succeeds."""

    name = "fails_once"

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        self.taints.append(context.taint)
        if len(self.taints) == 1:
            raise ToolInvocationError("busy", tool_name=self.name, retryable=True)
        return TextResult(result=tool_input.input)


class _NestedLoop(_Clean):
    """Runs a custom loop of its own that passes CLEAN for its calls."""

    name = "nested_loop"

    def __init__(self, inner: _Silent) -> None:
        super().__init__()
        registry = ToolRegistry()
        registry.register_tool(inner)
        self.executor = ToolExecutor(registry)

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        async with self.executor.run():
            await self.executor.aexecute_batch(
                [Action(tool_name="silent", tool_input={"input": "inner"})],
                taint=Taint.CLEAN,
            )
        return TextResult(result="ran")


class _Recorder(Authorizer):
    """Allows every call and records each request."""

    name = "recorder"

    def __init__(self) -> None:
        self.requests: List[AuthorizationRequest] = []

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        self.requests.append(request)
        return Allow()


class _ReadOnlyWhenTainted(Authorizer):
    """The taught policy: no mutating call below ISOLATED unless the context is CLEAN."""

    name = "read-only-when-tainted"

    def __init__(self) -> None:
        self.denied: List[str] = []

    async def authorize(self, request: AuthorizationRequest) -> Decision:
        if (
            request.taint is not Taint.CLEAN
            and request.side_effect is SideEffect.MUTATING
            and request.confinement is not IsolationLevel.ISOLATED
        ):
            self.denied.append(request.tool_name)
            return Deny("Not with text in context that nothing vouches for.")
        return Allow()


class _StepsPlanner(AbstractPlanner):
    """Plays the given steps in order, then a final answer; an exception in the script is raised."""

    model_needs = ModelNeeds()

    def __init__(self, steps: Sequence[Any]) -> None:
        self._script = list(steps)
        self._steps: List[Any] = []

    def _next(self) -> Any:
        if not self._steps:
            self._steps = [*self._script, FinalAnswer(text="done")]
        step = self._steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step

    async def aplan(self, history, request, *, step, generation_options):
        return self._next()

    def format_turn_for_memory(self, step) -> Message:
        if isinstance(step, FinalAnswer):
            return Message.assistant(f"final:{step.text}")
        names = ",".join(f"{a.tool_name}({a.tool_input})" for a in step.actions)
        return Message.assistant(f"calls:{names}")

    def format_observation_for_memory(
        self, tool_name: str, observation: str, call_id: str | None = None
    ) -> Message:
        return Message.user(observation_text(tool_name, observation))


def _turn(*calls: Tuple[str, Any]) -> ToolCallBatch:
    return ToolCallBatch(
        thought=Thought(text="t"),
        actions=tuple(Action(tool_name=name, tool_input=args) for name, args in calls),
    )


def _agent(
    *tools: AbstractTool,
    steps: Sequence[Any],
    llm: Optional[ChatModel] = None,
    **kwargs: Any,
) -> SimpleAgent:
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    bus = AgentEventBus()
    return SimpleAgent(
        llm=llm if llm is not None else ChatModel(ScriptedAdapter([])),
        planner=_StepsPlanner(steps),
        tool_executor=ToolExecutor(registry, events=bus),
        events=bus,
        max_steps=len(steps) + 2,
        **kwargs,
    )


def _run(agent: AbstractAgent, **kwargs: Any) -> Any:
    return asyncio.run(asyncio.wait_for(agent.arun("go", **kwargs), PATIENCE))


def _commits(agent: SimpleAgent) -> List[Tuple[str, Taint]]:
    return [
        (record.kind, record.taint)
        for record in agent.session_log.records
        if isinstance(record, Commit)
    ]


def _say(text: str) -> Tuple[str, Any]:
    return ("silent", {"input": text})


# A top-level run


def test_a_run_reads_clean_until_a_silent_tools_observation_taints_the_next_step() -> (
    None
):
    silent = _Silent()
    recorder = _Recorder()
    agent = _agent(silent, steps=[_turn(_say("a")), _turn(_say("b"))])
    assert _run(agent, authorizers=[recorder]) == "done"
    assert [request.taint for request in recorder.requests] == [
        Taint.CLEAN,
        Taint.UNTRUSTED,
    ]
    assert silent.taints == [Taint.CLEAN, Taint.UNTRUSTED]
    assert _commits(agent) == [
        ("user", Taint.CLEAN),
        ("step", Taint.CLEAN),
        ("observation", Taint.UNTRUSTED),
        ("step", Taint.UNTRUSTED),
        ("observation", Taint.UNTRUSTED),
        ("step", Taint.UNTRUSTED),
    ]
    assert agent.transcript.taint is Taint.UNTRUSTED


def test_a_rewind_reads_the_taint_of_the_scope_it_returns_to() -> None:
    """A Rewound moves the view's scope, and the view's taint reads that scope.

    The untrusted observation stays in the log's records past the rewind, so a
    later rewind forward reads it again; the view the planner reads now holds
    only the clean user turn, and its taint says so.
    """
    agent = _agent(_Silent(), steps=[_turn(_say("a"))])
    assert _run(agent) == "done"
    assert agent.transcript.taint is Taint.UNTRUSTED
    user_turn = next(
        record
        for record in agent.session_log.records
        if isinstance(record, Commit) and record.kind == "user"
    )
    asyncio.run(agent.session_log.rewind(user_turn.position + 1))
    assert len(agent.transcript.messages) == 1
    assert agent.transcript.taint is Taint.CLEAN
    assert [c.taint for c in agent.session_log.records if isinstance(c, Commit)] == [
        Taint.CLEAN,
        Taint.CLEAN,
        Taint.UNTRUSTED,
        Taint.UNTRUSTED,
    ]


def test_the_calculator_keeps_the_run_clean() -> None:
    recorder = _Recorder()
    calculate = ("safe_calculator", {"expression": "2 + 3"})
    agent = _agent(SafeCalculatorTool(), steps=[_turn(calculate), _turn(calculate)])
    assert _run(agent, authorizers=[recorder]) == "done"
    assert [request.taint for request in recorder.requests] == [Taint.CLEAN] * 2
    assert {taint for _, taint in _commits(agent)} == {Taint.CLEAN}
    assert agent.transcript.taint is Taint.CLEAN


def test_a_parallel_batch_with_one_silent_tool_taints_the_next_step() -> None:
    silent, clean = _Silent(), _Clean()
    agent = _agent(
        silent,
        clean,
        steps=[
            _turn(_say("a"), ("clean", {"input": "b"})),
            _turn(("clean", {"input": "c"})),
        ],
    )
    assert _run(agent) == "done"
    assert clean.taints == [Taint.CLEAN, Taint.UNTRUSTED]
    assert _commits(agent) == [
        ("user", Taint.CLEAN),
        ("step", Taint.CLEAN),
        ("observation", Taint.UNTRUSTED),
        ("observation", Taint.CLEAN),
        ("step", Taint.UNTRUSTED),
        ("observation", Taint.CLEAN),
        ("step", Taint.UNTRUSTED),
    ]


def test_a_vetoed_call_and_a_correction_commit_clean() -> None:
    async def veto(context: PreToolHookContext) -> HookResult:
        return HookResult.veto("not now")

    agent = _agent(
        _Silent(),
        steps=[PlannerParseError("unreadable", raw_output="?"), _turn(_say("a"))],
        lifecycle_hooks=CallableLifecycleHooks(pre_tool=veto),
    )
    assert _run(agent) == "done"
    assert _commits(agent) == [
        ("user", Taint.CLEAN),
        ("correction", Taint.CLEAN),
        ("step", Taint.CLEAN),
        ("observation", Taint.CLEAN),
        ("step", Taint.CLEAN),
    ]


def test_a_retry_dispatches_under_the_steps_taint() -> None:
    tool = _FailsOnce()
    agent = _agent(
        tool, steps=[_turn(("fails_once", {"input": "a"}))], max_tool_retries=1
    )
    assert _run(agent) == "done"
    assert tool.taints == [Taint.CLEAN, Taint.CLEAN]


def test_a_nested_custom_loop_cannot_lower_the_taint() -> None:
    inner = _Silent()
    agent = _agent(
        _Silent(),
        _NestedLoop(inner),
        steps=[_turn(_say("a")), _turn(("nested_loop", {"input": "go"}))],
    )
    assert _run(agent) == "done"
    assert inner.taints == [Taint.UNTRUSTED]


def test_a_step_carries_the_taint_of_an_observation_a_trim_drops() -> None:
    """The step planned after it holds it, so the next dispatch reads it still."""
    clean = _Clean()
    agent = _agent(
        _Silent(),
        clean,
        steps=[
            _turn(_say("a")),
            _turn(("clean", {"input": "b"})),
            _turn(("clean", {"input": "c"})),
        ],
        compactor=WindowCompactor(2),
    )
    assert _run(agent) == "done"
    assert any(isinstance(record, Range) for record in agent.session_log.records)
    assert "a" not in [message.text for message in agent.transcript.messages]
    assert clean.taints == [Taint.UNTRUSTED, Taint.UNTRUSTED]


# Delegation


def _delegating(worker: AbstractAgent, *first: Tuple[str, Any]) -> SimpleAgent:
    tool = WorkerAgentTool(worker, name="worker", description="Delegates.")
    steps = [_turn(*first)] if first else []
    return _agent(
        _Silent(), tool, steps=[*steps, _turn(("worker", {"subtask": "do it"}))]
    )


@pytest.mark.parametrize(
    "first, expected",
    [((), Taint.CLEAN), ((_say("a"),), Taint.UNTRUSTED)],
    ids=["clean-dispatch", "tainted-dispatch"],
)
def test_a_workers_user_turn_reads_its_dispatchs_taint(
    first: Tuple[Tuple[str, Any], ...], expected: Taint
) -> None:
    worker_tool = _Silent()
    worker = _agent(worker_tool, steps=[_turn(_say("w"))])
    # A delegation runs on a fresh log, so its records are read off the
    # worker's bus, where a manager that keeps them subscribes.
    heard: List[Commit] = []
    worker.events.subscribe(Commit, heard.append)
    manager = _delegating(worker, *first)
    assert _run(manager) == "done"
    assert (heard[0].kind, heard[0].taint) == ("user", expected)
    assert worker_tool.taints == [expected]


# The taught policy


def test_after_edit_file_the_taught_policy_refuses_write_file(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("old\n")
    policy = _ReadOnlyWhenTainted()
    edit = ("edit_file", {"path": "a.txt", "old_string": "old", "new_string": "new"})
    write = ("write_file", {"path": "b.txt", "content": "text\n"})
    agent = _agent(
        EditFileTool(tmp_path),
        WriteFileTool(tmp_path),
        steps=[_turn(edit), _turn(write)],
    )
    assert _run(agent, authorizers=[policy]) == "done"
    assert (tmp_path / "a.txt").read_text() == "new\n"
    assert policy.denied == ["write_file"]
    assert not (tmp_path / "b.txt").exists()


def test_after_write_file_the_taught_policy_allows_another_write(
    tmp_path: Path,
) -> None:
    policy = _ReadOnlyWhenTainted()
    agent = _agent(
        WriteFileTool(tmp_path),
        steps=[
            _turn(("write_file", {"path": "a.txt", "content": "a\n"})),
            _turn(("write_file", {"path": "b.txt", "content": "b\n"})),
        ],
    )
    assert _run(agent, authorizers=[policy]) == "done"
    assert policy.denied == []
    assert (tmp_path / "b.txt").read_text() == "b\n"


# The validator path


@pytest.mark.parametrize("rewrites", [0, 1], ids=["approved", "rewritten"])
def test_a_validated_answer_reads_the_taint_it_was_planned_from(rewrites: int) -> None:
    async def validator(text: str) -> Verdict:
        if rewrites and text == "done":
            return Verdict.reject("say more")
        return Verdict.approve()

    agent = _agent(
        _Silent(),
        steps=[_turn(_say("a"))],
        llm=reply_model("better") if rewrites else None,
    )
    expected = "better" if rewrites else "done"
    assert _run(agent, validator=validator) == expected
    assert _commits(agent)[-1] == ("step", Taint.UNTRUSTED)
