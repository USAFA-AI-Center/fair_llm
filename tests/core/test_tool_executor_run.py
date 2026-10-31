# <NOT_REVIEWED>
"""ToolExecutor.run: the one owner of a run's duties, and the scope every dispatch happens in."""

import asyncio
import json
import subprocess
import sys
from typing import Any, List, Optional

import pytest
from pydantic import BaseModel

from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    CapabilityAttenuationError,
    ConfigurationError,
    InvalidAgentInputError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ToolCallPreEvent
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import Action, Message
from fairlib.core.security_context import (
    current_security_manager,
    security_manager_scope,
)
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import SideEffect, TextResult, ToolOutput, ToolRunContext
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.security.basic_security_manager import BasicSecurityManager
from tests.modules.planning.scripted_model import ReplyModel


class _Input(BaseModel):
    text: str


class _Tool(AbstractTool):
    description = "Records its run starts and its calls."
    input_schema = _Input
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self, name: str = "probe") -> None:
        self.name = name
        self.run_ids: List[str] = []
        self.calls = 0
        self.manager_seen: Any = None

    async def on_run_start(self, context: ToolRunContext) -> None:
        self.run_ids.append(context.run_id)

    async def acall(self, tool_input: _Input) -> ToolOutput:
        self.calls += 1
        self.manager_seen = current_security_manager()
        return TextResult(result=tool_input.text)


class _FailsToStart(_Tool):
    def __init__(self, failure: Exception) -> None:
        super().__init__("fails_to_start")
        self.failure = failure

    async def on_run_start(self, context: ToolRunContext) -> None:
        raise self.failure


class _Manager(BasicSecurityManager):
    """Counts the runs it begins."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.begun = 0

    def begin_run(self) -> None:
        self.begun += 1
        super().begin_run()


def _executor(
    *tools: AbstractTool, manager: Optional[BasicSecurityManager] = None
) -> ToolExecutor:
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    return ToolExecutor(registry, manager)


def _call(tool: str = "probe") -> Action:
    return Action(tool_name=tool, tool_input={"text": "hi"})


def _final(text: str) -> str:
    return json.dumps(
        {
            "thought": "done",
            "action": {"tool_name": "final_answer", "tool_input": {"text": text}},
        }
    )


def _tool_call(tool: str, text: str) -> str:
    return json.dumps(
        {
            "thought": "use it",
            "action": {"tool_name": tool, "tool_input": {"text": text}},
        }
    )


class _ScriptedModel(ReplyModel):
    """Answers each call with the next scripted reply."""

    def __init__(self, *replies: str) -> None:
        super().__init__(replies[0])
        self.replies = list(replies)
        self.calls = 0

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        reply = self.replies[self.calls % len(self.replies)]
        self.calls += 1
        return Message.assistant(reply)


def _agent(model: ReplyModel, executor: ToolExecutor, **kwargs: Any) -> SimpleAgent:
    planner = ReActPlanner(
        llm=model, tool_registry=executor.tool_registry, stream=False
    )
    return SimpleAgent(
        model, planner, WorkingMemory(), tool_executor=executor, **kwargs
    )


# The run's duties


@pytest.mark.asyncio
async def test_run_starts_every_tool_in_registration_order_with_one_minted_id() -> None:
    first, second = _Tool("zeta"), _Tool("alpha")
    executor = _executor(first, second)
    async with executor.run() as run_id:
        assert first.run_ids == [run_id]
        assert second.run_ids == [run_id]
    assert isinstance(run_id, str) and run_id


@pytest.mark.asyncio
async def test_run_uses_the_id_the_caller_gives_and_mints_a_new_one_otherwise() -> None:
    tool = _Tool()
    executor = _executor(tool)
    async with executor.run(run_id="given") as given:
        assert given == "given"
    async with executor.run() as minted_once:
        pass
    async with executor.run() as minted_twice:
        pass
    assert minted_once != minted_twice
    assert tool.run_ids == ["given", minted_once, minted_twice]


@pytest.mark.asyncio
async def test_run_binds_its_own_manager_and_resets_on_every_exit() -> None:
    manager = _Manager()
    tool = _Tool()
    executor = _executor(tool, manager=manager)
    assert current_security_manager() is None
    async with executor.run():
        assert current_security_manager() is manager
        await executor.aexecute("probe", {"text": "hi"})
    assert tool.manager_seen is manager
    assert current_security_manager() is None
    with pytest.raises(ZeroDivisionError):
        async with executor.run():
            raise ZeroDivisionError
    assert current_security_manager() is None


@pytest.mark.asyncio
async def test_run_with_no_manager_keeps_the_enclosing_scope() -> None:
    scope = _Manager()
    executor = _executor(_Tool())
    with security_manager_scope(scope):
        async with executor.run():
            assert current_security_manager() is scope
        assert current_security_manager() is scope
    assert scope.begun == 0


@pytest.mark.asyncio
async def test_run_begins_the_run_on_its_own_manager_before_any_tool_starts() -> None:
    order: List[str] = []

    class _Ordered(_Manager):
        def begin_run(self) -> None:
            order.append("begin_run")
            super().begin_run()

    class _Starts(_Tool):
        async def on_run_start(self, context: ToolRunContext) -> None:
            order.append("on_run_start")

    manager = _Ordered()
    executor = _executor(_Starts(), manager=manager)
    async with executor.run():
        pass
    assert order == ["begin_run", "on_run_start"]
    assert manager.begun == 1


@pytest.mark.asyncio
async def test_a_begin_run_that_is_not_callable_is_refused_before_any_tool_starts() -> (
    None
):
    class _Held(BasicSecurityManager):
        begin_run = "not a method"  # type: ignore[assignment]

    tool = _Tool()
    executor = _executor(tool, manager=_Held())
    with pytest.raises(ConfigurationError, match="begin_run"):
        async with executor.run():
            pytest.fail("the run must not start")
    assert tool.run_ids == []
    assert current_security_manager() is None


@pytest.mark.asyncio
async def test_a_manager_wider_than_the_enclosing_scope_is_refused_at_entry() -> None:
    narrow = _Manager(capability_bag=CapabilityBag())
    wide = _Manager(capability_bag=CapabilityBag(tools=frozenset({"probe"})))
    tool = _Tool()
    executor = _executor(tool, manager=wide)
    with security_manager_scope(narrow):
        with pytest.raises(CapabilityAttenuationError):
            async with executor.run():
                pytest.fail("the run must not start")
        assert current_security_manager() is narrow
    assert wide.begun == 0
    assert tool.run_ids == []


@pytest.mark.asyncio
async def test_a_fairlib_error_from_on_run_start_propagates_and_stops_the_rest() -> (
    None
):
    failure = ConfigurationError("cannot start")
    after = _Tool("after")
    executor = _executor(_FailsToStart(failure), after)
    with pytest.raises(ConfigurationError) as info:
        async with executor.run():
            pytest.fail("the run must not start")
    assert info.value is failure
    assert after.run_ids == []
    assert current_security_manager() is None


@pytest.mark.asyncio
async def test_any_other_error_from_on_run_start_is_wrapped_naming_the_tool() -> None:
    executor = _executor(_FailsToStart(RuntimeError("boom")))
    with pytest.raises(ToolInvocationError) as info:
        async with executor.run():
            pytest.fail("the run must not start")
    assert info.value.tool_name == "fails_to_start"
    with pytest.raises(ConfigurationError, match="outside a run"):
        await executor.aexecute("fails_to_start", {"text": "hi"})


# Nesting


@pytest.mark.asyncio
async def test_a_nested_run_does_every_duty_again_and_the_outer_run_stands_after_it() -> (
    None
):
    manager = _Manager()
    tool = _Tool()
    executor = _executor(tool, manager=manager)
    async with executor.run(run_id="outer"):
        async with executor.run(run_id="inner"):
            assert tool.run_ids == ["outer", "inner"]
            assert manager.begun == 2
            await executor.aexecute("probe", {"text": "inside"})
        assert current_security_manager() is manager
        await executor.aexecute("probe", {"text": "after the inner run"})
    assert tool.calls == 2
    assert current_security_manager() is None
    with pytest.raises(ConfigurationError, match="outside a run"):
        await executor.aexecute("probe", {"text": "after the outer run"})


@pytest.mark.asyncio
async def test_a_run_of_another_executor_does_not_admit_this_one() -> None:
    this, other = _executor(_Tool()), _executor(_Tool())
    async with other.run():
        with pytest.raises(ConfigurationError, match="outside a run"):
            await this.aexecute("probe", {"text": "hi"})


@pytest.mark.asyncio
async def test_a_nested_run_inside_a_run_of_another_executor_holds_its_own_manager() -> (
    None
):
    outer_manager, inner_manager = _Manager(), _Manager()
    inner_tool = _Tool()
    outer = _executor(_Tool(), manager=outer_manager)
    inner = _executor(inner_tool, manager=inner_manager)
    async with outer.run():
        async with inner.run():
            await inner.aexecute("probe", {"text": "hi"})
        assert current_security_manager() is outer_manager
    assert inner_tool.manager_seen is inner_manager
    assert (outer_manager.begun, inner_manager.begun) == (1, 1)


@pytest.mark.asyncio
async def test_concurrent_runs_on_one_executor_keep_their_own_scope() -> None:
    tool = _Tool()
    executor = _executor(tool)
    inside = asyncio.Event()
    finish = asyncio.Event()

    async def holds_a_run() -> None:
        async with executor.run():
            inside.set()
            await finish.wait()

    holder = asyncio.create_task(holds_a_run())
    await asyncio.wait_for(inside.wait(), 30)
    # Another task, started outside any run, is not admitted by holder's run.
    with pytest.raises(ConfigurationError, match="outside a run"):
        await executor.aexecute("probe", {"text": "hi"})
    finish.set()
    await holder
    assert tool.calls == 0


@pytest.mark.asyncio
async def test_a_task_a_run_starts_is_in_that_run() -> None:
    tool = _Tool()
    executor = _executor(tool)
    async with executor.run():
        await asyncio.gather(
            executor.aexecute("probe", {"text": "a"}),
            executor.aexecute("probe", {"text": "b"}),
        )
    assert tool.calls == 2


# Dispatch outside a run


@pytest.mark.asyncio
async def test_aexecute_outside_a_run_is_refused_before_anything_happens() -> None:
    bus = AgentEventBus()
    seen: List[object] = []
    bus.subscribe(ToolCallPreEvent, seen.append)
    tool = _Tool()
    executor = ToolExecutor(_executor(tool).tool_registry, events=bus)
    with pytest.raises(ConfigurationError, match="outside a run"):
        await executor.aexecute("probe", {"text": "hi"})
    assert tool.calls == 0
    assert seen == []


@pytest.mark.asyncio
@pytest.mark.parametrize("calls", [[], [_call()]], ids=["empty", "one_call"])
async def test_aexecute_batch_outside_a_run_is_refused(calls: List[Action]) -> None:
    tool = _Tool()
    executor = _executor(tool)
    with pytest.raises(ConfigurationError, match="outside a run"):
        await executor.aexecute_batch(calls)
    assert tool.calls == 0


# A refusal stays a result in the batch


@pytest.mark.asyncio
async def test_aexecute_batch_returns_a_refusal_and_does_not_raise_it() -> None:
    """A custom loop that ignores a refusal sees a failed result, as the docstring says."""
    wide = _Manager(capability_bag=CapabilityBag(tools=frozenset({"probe"})))
    narrow = _Manager(capability_bag=CapabilityBag())
    tool = _Tool()
    executor = _executor(tool, manager=wide)
    async with executor.run():
        with security_manager_scope(narrow):
            results = await executor.aexecute_batch([_call()])
    assert tool.calls == 0
    assert not results[0].succeeded
    assert isinstance(results[0].security_refusal, CapabilityAttenuationError)


# The agent uses run()


def test_simple_agent_opens_exactly_one_run_and_mints_no_id_of_its_own() -> None:
    opened: List[Optional[str]] = []

    class _Counting(ToolExecutor):
        def run(self, *, run_id: Optional[str] = None) -> Any:
            opened.append(run_id)
            return super().run(run_id=run_id)

    tool = _Tool()
    executor = _Counting(_executor(tool).tool_registry)
    model = _ScriptedModel(_tool_call("probe", "x"), _final("done"))
    assert asyncio.run(_agent(model, executor).arun("go")) == "done"
    assert opened == [None]
    assert len(tool.run_ids) == 1


def test_simple_agent_refused_input_starts_no_run() -> None:
    manager = _Manager()
    tool = _Tool()
    executor = _executor(tool, manager=manager)
    agent = _agent(_ScriptedModel(_final("done")), executor)
    with pytest.raises(InvalidAgentInputError):
        asyncio.run(agent.arun(Message.assistant("not a user turn")))
    assert tool.run_ids == []
    assert manager.begun == 0


def test_simple_agent_refuses_an_executor_that_is_not_a_tool_executor() -> None:
    class _Duck:
        security_manager = None
        event_bus = None
        tool_registry = None

    model = _ScriptedModel(_final("done"))
    with pytest.raises(ConfigurationError, match="ToolExecutor"):
        SimpleAgent(
            model,
            ReActPlanner(llm=model, tool_registry=ToolRegistry(), stream=False),
            WorkingMemory(),
            tool_executor=_Duck(),  # type: ignore[arg-type]
        )


def test_a_nested_run_on_a_shared_model_and_bus_leaves_the_outer_run_bound() -> None:
    """The nested agent's unbind removes one binding, so the outer run's calls still report."""

    class _BoundAtEachCall(_ScriptedModel):
        def __init__(self, *replies: str) -> None:
            super().__init__(*replies)
            self.bound_at_call: List[bool] = []

        def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
            self.bound_at_call.append(id(bus) in (self._bound_buses or {}))
            return super().invoke(messages, **kwargs)

    bus = AgentEventBus()
    model = _BoundAtEachCall(
        _tool_call("nest", "x"),  # outer, step one
        _final("inner done"),  # inner
        _final("outer done"),  # outer, step two, after the inner unbind
    )
    inner = _agent(model, _executor(_Tool()), events=bus)

    class _Nest(_Tool):
        async def acall(self, tool_input: _Input) -> ToolOutput:
            return TextResult(result=await inner.arun("inner task"))

    outer = _agent(model, _executor(_Nest("nest")), events=bus)
    assert asyncio.run(outer.arun("outer task")) == "outer done"
    assert model.bound_at_call == [True, True, True]
    assert not model._bound_buses


# The module's home


def test_the_executor_imports_first_in_a_fresh_interpreter_with_nothing_from_modules() -> (
    None
):
    code = (
        "import sys, typing\n"
        "from fairlib.core.tool_executor import ToolExecutor\n"
        "hints = typing.get_type_hints(ToolExecutor.bind_event_bus)\n"
        "assert hints['bus'].__name__ == 'AgentEventBus'\n"
        "typing.get_type_hints(ToolExecutor.__init__)\n"
        "above = [name for name in sys.modules if name.startswith('fairlib.modules')]\n"
        "assert not above, above\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(
    "module",
    [
        "fairlib.core.interfaces.executor",
        "fairlib.modules.action.executor",
    ],
)
def test_the_old_homes_are_gone(module: str) -> None:
    with pytest.raises(ImportError):
        __import__(module)


def test_the_root_names_only_the_concrete_executor() -> None:
    import fairlib

    assert fairlib.ToolExecutor is ToolExecutor
    assert not hasattr(fairlib, "AbstractToolExecutor")
    assert "AbstractToolExecutor" not in fairlib.__all__
    assert not hasattr(ToolExecutor, "start_run")
