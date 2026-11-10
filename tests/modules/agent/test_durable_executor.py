# <NOT_REVIEWED>
# tests/modules/agent/test_durable_executor.py
"""An agent's model calls and tool calls run through its durable executor, and replay.

A run recorded through an executor that replays is run again by a fresh agent
over a fresh log whose model and tool would fail if reached: it answers the
same, writes the same records and asks for the same activities. The loop
between the two seams reads no clock, randomness or fresh id.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import json
import textwrap
from dataclasses import replace
from typing import Any, List, Optional

import pytest

from fairlib.conformance.partners import (
    MinimalDurableExecutor,
    MinimalPlanner,
    MinimalTool,
    ScriptedAdapter,
)
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.events import Verdict
from fairlib.core.interfaces.durable_executor import AbstractDurableExecutor
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.session_records import Pending
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import StringInput, ToolCallContext, ToolOutput
from fairlib.modules.agent import simple_agent
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from tests.conformance.recording_executor import RecordingExecutor

PATIENCE = 5.0
CALL = "CALL\n" + json.dumps({"tool": "minimal_echo", "input": {"input": "hello"}})


class _FlakyEcho(MinimalTool):
    """Times out on its first call and echoes after; counts its calls."""

    def __init__(self) -> None:
        self.calls = 0

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        self.calls += 1
        if self.calls == 1:
            raise ToolInvocationError(
                "timed out", tool_name=self.name, kind=ToolInvocationError.Kind.TIMEOUT
            )
        return await super().acall(tool_input, context)


def _agent(
    replies: List[str], tool: AbstractTool, executor: Optional[Any]
) -> SimpleAgent:
    llm = ChatModel(ScriptedAdapter(replies))
    registry = ToolRegistry()
    registry.register_tool(tool)
    return SimpleAgent(
        llm,
        MinimalPlanner(llm, registry),
        tool_executor=ToolExecutor(registry),
        max_tool_retries=1,
        durable_executor=executor,
    )


async def _first_draft_rejected(answer: str) -> Verdict:
    return Verdict.reject("Say more.") if answer == "first draft" else Verdict.approve()


def _records(agent: SimpleAgent) -> List[Any]:
    """The agent's log records, apart from the ids each fresh log and run mint."""
    return [
        replace(record, session_id="", run_state=replace(record.run_state, run_id="r"))
        if isinstance(record, Pending)
        else replace(record, session_id="")
        for record in agent.session_log.records
    ]


def _run(agent: SimpleAgent) -> Any:
    return asyncio.run(
        asyncio.wait_for(
            agent.arun("go", validator=_first_draft_rejected, max_retries=1), PATIENCE
        )
    )


def test_a_recorded_run_replays_without_its_model_or_its_tool() -> None:
    recorded = RecordingExecutor()
    tool = _FlakyEcho()
    first = _agent([CALL, "ANSWER\nfirst draft", "second draft"], tool, recorded)
    assert _run(first) == "second draft"
    assert tool.calls == 2
    assert [key[0] for key in recorded.keys] == ["model", "tool", "tool"] + 2 * [
        "model"
    ]
    assert [key[2] for key in recorded.keys] == [1, 1, 2, 1, 2]

    replayed = RecordingExecutor(recorded.record)
    unreached = _FlakyEcho()
    second = _agent([], unreached, replayed)
    assert _run(second) == "second draft"
    assert unreached.calls == 0
    assert replayed.keys == recorded.keys
    assert _records(second) == _records(first)


def test_without_an_executor_each_call_is_awaited_directly() -> None:
    tool = _FlakyEcho()
    agent = _agent([CALL, "ANSWER\nfirst draft", "second draft"], tool, None)
    assert _run(agent) == "second draft"
    assert tool.calls == 2


async def _open_a_run(value: Any) -> None:
    async with ToolExecutor(ToolRegistry()).run(durable_executor=value):
        pass


class _YieldingKeys(MinimalDurableExecutor):
    """Records each model call's run id, step and attempt, and yields before it."""

    def __init__(self) -> None:
        self.keys: List[Any] = []

    async def model_call(self, call, *, run_id, step, attempt) -> Any:
        self.keys.append((run_id, step, attempt))
        await asyncio.sleep(0)
        return await call()


def test_two_agents_in_flight_count_their_attempts_apart() -> None:
    keys = _YieldingKeys()

    async def rejects_the_draft(answer: str) -> Verdict:
        return Verdict.reject("Say more.") if answer == "draft" else Verdict.approve()

    async def both() -> Any:
        return await asyncio.gather(
            *(
                _agent(2 * ["ANSWER\ndraft"], MinimalTool(), keys).arun(
                    goal, validator=rejects_the_draft, max_retries=1
                )
                for goal in ("one", "two")
            )
        )

    asyncio.run(asyncio.wait_for(both(), PATIENCE))
    runs = {run_id for run_id, _, _ in keys.keys}
    assert len(runs) == 2
    for run in runs:
        assert [key[1:] for key in keys.keys if key[0] == run] == [(0, 1), (0, 2)]


@pytest.mark.parametrize("value", [object(), MinimalDurableExecutor, "executor"])
@pytest.mark.parametrize(
    "owner",
    [
        lambda value: _agent([], MinimalTool(), value),
        lambda value: asyncio.run(_open_a_run(value)),
    ],
    ids=["agent", "run"],
)
def test_anything_but_a_durable_executor_is_refused_by_the_agent_and_the_run(
    owner: Any, value: object
) -> None:
    with pytest.raises(ConfigurationError, match="AbstractDurableExecutor"):
        owner(value)


def test_a_delegated_run_gets_none_of_the_managers_executor() -> None:
    worker = _agent(["ANSWER\nworked"], MinimalTool(), None)
    helper = WorkerAgentTool(worker, name="helper", description="Does the subtask.")
    delegate = json.dumps({"tool": "helper", "input": {"subtask": "work"}})
    recorded = RecordingExecutor()
    manager = _agent([f"CALL\n{delegate}", "ANSWER\ndone"], helper, recorded)
    assert asyncio.run(asyncio.wait_for(manager.arun("go"), PATIENCE)) == "done"
    assert [key[0] for key in recorded.keys] == ["model", "tool", "model"]


# The loop between the seams is replay-safe by structure.

_LOOP = ("_arun_loop", "_act", "_resume_pass", "_finalize_answer", "_run_turns")
_UNSAFE = {"uuid", "random", "secrets", "time", "datetime"}
_HELD = {"llm": ChatModel, "planner": AbstractPlanner}


def _callee(call: ast.Call) -> str:
    func = call.func
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")


def _held(node: ast.AST) -> bool:
    return ast.unparse(node).split(".")[:2] in (["self", "llm"], ["self", "planner"])


def _reaches_the_model(call: ast.Call) -> bool:
    """A call on self.llm or self.planner, or one handed either, whose callee is async.

    A callee that cannot be looked up counts as async, so the check fails closed.
    """
    func, handed = call.func, [*call.args, *(word.value for word in call.keywords)]
    if isinstance(func, ast.Attribute) and _held(func.value):
        owner = _HELD.get(ast.unparse(func.value).split(".")[-1])
        target = None if owner is None else getattr(owner, func.attr, None)
    elif any(_held(node) for node in handed):
        target = getattr(simple_agent, _callee(call), None)
    else:
        return False
    return (
        not callable(target)
        or inspect.iscoroutinefunction(target)
        or inspect.isasyncgenfunction(target)
    )


def test_the_loop_names_no_clock_randomness_or_fresh_id() -> None:
    for name in _LOOP:
        source = textwrap.dedent(inspect.getsource(getattr(SimpleAgent, name)))
        named = {n.id for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Name)}
        assert not named & _UNSAFE, name


def test_every_model_request_runs_inside_a_closure_handed_to_the_model_seam() -> None:
    tree = ast.parse(inspect.getsource(simple_agent))
    handed = {
        call.args[0].id
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and _callee(call) == "_model_call"
        and isinstance(call.args[0], ast.Name)
    }
    found: List[tuple] = []

    def visit(node: ast.AST, inside: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(child, child.name)
                continue
            if isinstance(child, ast.Call) and _reaches_the_model(child):
                found.append((inside, ast.unparse(child.func)))
            visit(child, inside)

    visit(tree, "")
    assert {inside for inside, _ in found} == handed, found


def test_the_interface_declares_its_two_seams_and_replays() -> None:
    assert AbstractDurableExecutor.__abstractmethods__ == {
        "replays",
        "model_call",
        "tool_call",
    }
