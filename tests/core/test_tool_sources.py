# tests/core/test_tool_sources.py
"""Tool sources feed the concrete ToolRegistry, and ToolExecutor.run owns their life."""

import asyncio
import json
import logging
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence

import pytest
from pydantic import BaseModel, RootModel

import fairlib
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import (
    ConfigurationError,
    MCPError,
    ToolInvocationError,
    ToolNotFoundError,
)
from fairlib.core.interfaces.tool_source import ToolSource
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import Action
from fairlib.core.model_events import ModelRequest
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import _HOLDS, ToolRegistry
from fairlib.core.types import (
    SideEffect,
    TextResult,
    ToolCallContext,
    ToolOutput,
    ToolRunContext,
    ToolSourceContext,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.planning.react_planner import ReActPlanner
from tests.fake_adapter import FakeAdapter, fake_capabilities
from tests.modules.planning.scripted_model import reply_adapter, reply_model


class _Input(BaseModel):
    text: str


class _Tool(AbstractTool):
    description = "Records its run starts and answers with its input."
    input_schema = _Input
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self, name: str) -> None:
        self.name = name
        self.run_ids: List[str] = []

    async def on_run_start(self, context: ToolRunContext) -> None:
        self.run_ids.append(context.run_id)

    async def acall(self, tool_input: _Input, context: ToolCallContext) -> ToolOutput:
        return TextResult(result=tool_input.text)


class _Source(ToolSource):
    """Lists what by_step answers for each step, and records every call it gets."""

    def __init__(
        self,
        source_id: str = "s",
        tools: Sequence[AbstractTool] = (),
        by_step: Optional[Callable[[int], Sequence[AbstractTool]]] = None,
    ) -> None:
        self.id = source_id
        self._by_step = by_step if by_step is not None else lambda step: tools
        self.calls: List[str] = []
        self.contexts: List[ToolSourceContext] = []

    async def open(self, context: ToolSourceContext) -> None:
        self.calls.append("open")
        self.contexts.append(context)

    async def tools(self, context: ToolSourceContext) -> Sequence[AbstractTool]:
        self.calls.append("tools")
        self.contexts.append(context)
        return self._by_step(context.step)

    async def close(self) -> None:
        self.calls.append("close")


def _registry(*sources: ToolSource) -> ToolRegistry:
    registry = ToolRegistry()
    for source in sources:
        registry.add_source(source)
    return registry


class _BodyFailed(Exception):
    pass


# Adding a source.


def test_the_contract_is_abstract_on_tools_and_defaults_open_and_close() -> None:
    assert ToolSource.__abstractmethods__ == {"tools"}

    class _Bare(ToolSource):
        id = "bare"

        async def tools(self, context: ToolSourceContext) -> Sequence[AbstractTool]:
            return ()

    bare = _Bare()
    context = ToolSourceContext(run_id="r", step=0)
    assert asyncio.run(bare.open(context)) is None
    assert asyncio.run(bare.close()) is None


def test_the_context_is_frozen() -> None:
    context = ToolSourceContext(run_id="r", step=2)
    with pytest.raises(AttributeError):
        context.step = 3  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.parametrize("not_a_source", [object(), "mcp", ToolRegistry(), None])
def test_add_source_refuses_what_is_not_a_tool_source(not_a_source: object) -> None:
    with pytest.raises(ConfigurationError, match="ToolSource"):
        ToolRegistry().add_source(not_a_source)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("bad_id", ["", "   ", None, 7])
def test_add_source_refuses_an_id_that_is_not_a_name(bad_id: object) -> None:
    with pytest.raises(ConfigurationError, match="id"):
        ToolRegistry().add_source(_Source(bad_id))  # pyright: ignore[reportArgumentType]


def test_add_source_refuses_an_id_read_that_raises() -> None:
    class _NoId(ToolSource):
        @property
        def id(self) -> str:  # pyright: ignore[reportIncompatibleVariableOverride]
            raise RuntimeError("no id")

        async def tools(self, context: ToolSourceContext) -> Sequence[AbstractTool]:
            return ()

    with pytest.raises(ConfigurationError, match="id"):
        ToolRegistry().add_source(_NoId())


def test_add_source_refuses_a_second_source_under_one_id() -> None:
    registry = _registry(_Source("same"))
    with pytest.raises(ConfigurationError, match="same"):
        registry.add_source(_Source("same"))


@pytest.mark.asyncio
async def test_add_source_is_refused_while_a_run_holds_the_registry() -> None:
    registry = ToolRegistry()
    async with ToolExecutor(registry).run():
        with pytest.raises(ConfigurationError, match="run"):
            registry.add_source(_Source())
    registry.add_source(_Source())


# What a run does with a source.


@pytest.mark.asyncio
async def test_a_run_opens_refreshes_and_closes_a_source_in_order() -> None:
    tool = _Tool("from_source")
    source = _Source(tools=[tool])
    registry = _registry(source)
    assert registry.get_all_tools() == {}
    async with ToolExecutor(registry).run(run_id="r1"):
        assert source.calls == ["open", "tools"]
        assert registry.get_by_name("from_source") is tool
        assert registry.get_all_tools() == {"from_source": tool}
    assert source.calls == ["open", "tools", "close"]
    assert source.contexts == [
        ToolSourceContext(run_id="r1", step=0),
        ToolSourceContext(run_id="r1", step=0),
    ]


@pytest.mark.asyncio
async def test_a_tool_of_a_source_is_dispatched_like_a_registered_one() -> None:
    registry = _registry(_Source(tools=[_Tool("from_source")]))
    executor = ToolExecutor(registry)
    async with executor.run():
        observation = await executor.aexecute("from_source", {"text": "hello"})
    assert "hello" in observation


@pytest.mark.asyncio
async def test_a_refresh_is_refused_outside_a_run() -> None:
    executor = ToolExecutor(ToolRegistry())
    with pytest.raises(ConfigurationError, match="outside a run"):
        await executor.refresh_tools(0)


@pytest.mark.asyncio
async def test_a_refresh_reads_the_step_it_is_told() -> None:
    early, late = _Tool("early"), _Tool("late")
    source = _Source(by_step=lambda step: [early] if step == 0 else [late])
    registry = _registry(source)
    executor = ToolExecutor(registry)
    async with executor.run(run_id="r"):
        assert set(registry.get_all_tools()) == {"early"}
        await executor.refresh_tools(3)
        assert set(registry.get_all_tools()) == {"late"}
    assert source.contexts[-1] == ToolSourceContext(run_id="r", step=3)


@pytest.mark.asyncio
async def test_a_nested_run_reads_under_its_own_run_id() -> None:
    source = _Source()
    executor = ToolExecutor(_registry(source))
    async with executor.run(run_id="outer"):
        async with executor.run(run_id="inner"):
            await executor.refresh_tools(1)
        await executor.refresh_tools(2)
    assert source.contexts[-2].run_id == "inner"
    assert source.contexts[-1].run_id == "outer"


@pytest.mark.asyncio
async def test_a_registry_with_no_source_reads_nothing_new() -> None:
    registry = ToolRegistry()
    tool = _Tool("own")
    registry.register_tool(tool)
    executor = ToolExecutor(registry)
    async with executor.run(run_id="r"):
        await executor.refresh_tools(1)
    assert registry.get_all_tools() == {"own": tool}
    assert tool.run_ids == ["r"]


def test_source_tools_list_first_with_the_latest_source_ahead() -> None:
    first, second, own = _Tool("first"), _Tool("second"), _Tool("own")
    registry = ToolRegistry()
    registry.register_tool(own)
    registry.add_source(_Source("a", tools=[first]))
    registry.add_source(_Source("b", tools=[second]))

    async def read() -> List[str]:
        async with ToolExecutor(registry).run():
            return list(registry.get_all_tools())

    assert asyncio.run(read()) == ["second", "first", "own"]


# Close, on every path.


@pytest.mark.asyncio
async def test_close_runs_when_the_body_fails() -> None:
    source = _Source()
    with pytest.raises(_BodyFailed):
        async with ToolExecutor(_registry(source)).run():
            raise _BodyFailed()
    assert source.calls[-1] == "close"


@pytest.mark.asyncio
async def test_close_runs_when_the_body_is_cancelled() -> None:
    source = _Source()
    entered = asyncio.Event()

    async def body() -> None:
        async with ToolExecutor(_registry(source)).run():
            entered.set()
            await asyncio.sleep(30)

    task = asyncio.create_task(body())
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert source.calls[-1] == "close"


@pytest.mark.asyncio
async def test_close_runs_when_the_first_refresh_is_refused() -> None:
    source = _Source(tools=[_Tool("twin"), _Tool("twin")])
    with pytest.raises(ConfigurationError, match="twin"):
        async with ToolExecutor(_registry(source)).run():
            pass
    assert source.calls == ["open", "tools", "close"]


@pytest.mark.asyncio
async def test_close_runs_when_a_tool_refuses_to_start() -> None:
    class _Refuses(_Tool):
        async def on_run_start(self, context: ToolRunContext) -> None:
            raise ConfigurationError("not today")

    source = _Source(tools=[_Refuses("refuses")])
    with pytest.raises(ConfigurationError, match="not today"):
        async with ToolExecutor(_registry(source)).run():
            pass
    assert source.calls == ["open", "tools", "close"]


@pytest.mark.asyncio
async def test_an_open_that_fails_closes_the_sources_before_it_and_not_itself() -> None:
    class _NoOpen(_Source):
        async def open(self, context: ToolSourceContext) -> None:
            self.calls.append("open")
            raise MCPError("unreachable")

    before, failing, after = _Source("a"), _NoOpen("b"), _Source("c")
    with pytest.raises(MCPError, match="unreachable"):
        async with ToolExecutor(_registry(before, failing, after)).run():
            pass
    assert before.calls == ["open", "close"]
    assert failing.calls == ["open"]
    assert after.calls == []


@pytest.mark.asyncio
async def test_a_close_that_fails_is_logged_and_leaves_the_outcome_and_the_rest(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _NoClose(_Source):
        async def close(self) -> None:
            self.calls.append("close")
            raise OSError("broken pipe")

    first, failing = _Source("a"), _NoClose("b")
    with caplog.at_level(logging.WARNING, logger="fairlib.core.tool_registry"):
        async with ToolExecutor(_registry(first, failing)).run():
            pass
    assert first.calls[-1] == "close"
    assert failing.calls[-1] == "close"
    assert any("'b'" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_a_close_that_fails_does_not_replace_the_error_of_the_run() -> None:
    class _NoClose(_Source):
        async def close(self) -> None:
            raise OSError("broken pipe")

    with pytest.raises(_BodyFailed):
        async with ToolExecutor(_registry(_NoClose())).run():
            raise _BodyFailed()


@pytest.mark.asyncio
async def test_a_cancellation_in_close_still_closes_the_rest() -> None:
    class _Cancelled(_Source):
        async def close(self) -> None:
            raise asyncio.CancelledError()

    first = _Source("a")
    with pytest.raises(asyncio.CancelledError):
        async with ToolExecutor(_registry(first, _Cancelled("b"))).run():
            pass
    assert first.calls[-1] == "close"


# A failure of the source is typed.


@pytest.mark.asyncio
@pytest.mark.parametrize("member", ["open", "tools"])
async def test_a_raw_failure_of_a_source_is_refused_naming_it(member: str) -> None:
    class _Broken(_Source):
        async def open(self, context: ToolSourceContext) -> None:
            if member == "open":
                raise ValueError("hidden detail")

        async def tools(self, context: ToolSourceContext) -> Sequence[AbstractTool]:
            raise ValueError("hidden detail")

    with pytest.raises(ConfigurationError) as caught:
        async with ToolExecutor(_registry(_Broken("flaky"))).run():
            pass
    assert "'flaky'" in str(caught.value)
    assert member in str(caught.value)
    assert isinstance(caught.value.__cause__, ValueError)


@pytest.mark.asyncio
async def test_a_typed_failure_of_a_source_propagates_as_it_is() -> None:
    class _Typed(_Source):
        async def tools(self, context: ToolSourceContext) -> Sequence[AbstractTool]:
            raise MCPError("server gone")

    with pytest.raises(MCPError, match="server gone"):
        async with ToolExecutor(_registry(_Typed())).run():
            pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [None, "not tools", 7, {"a": 1}, (tool for tool in ())],
    ids=["none", "str", "int", "dict", "generator"],
)
async def test_an_answer_that_is_not_a_sequence_of_tools_is_refused(
    answer: object,
) -> None:
    class _Odd(_Source):
        async def tools(self, context: ToolSourceContext) -> Any:
            return answer

    with pytest.raises(ConfigurationError, match="sequence"):
        async with ToolExecutor(_registry(_Odd())).run():
            pass


# Every tool of a source meets what registration asks.


def _missing_description() -> AbstractTool:
    tool = _Tool("no_description")
    tool.description = 7  # pyright: ignore[reportAttributeAccessIssue]
    return tool


def _root_model_schema() -> AbstractTool:
    tool = _Tool("root_schema")
    tool.input_schema = RootModel[str]
    return tool


def _bad_egress() -> AbstractTool:
    tool = _Tool("bad_egress")
    tool.network_egress = "example.org"
    return tool


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("build", "needle"),
    [
        (_missing_description, "description"),
        (_root_model_schema, "input_schema"),
        (_bad_egress, "network_egress"),
        (lambda: _Tool("final_answer"), "reserved"),
        (lambda: _Tool("two\nlines"), "line break"),
        (lambda: object(), "name"),
    ],
    ids=["declaration", "schema", "egress", "reserved", "name", "not_a_tool"],
)
async def test_a_tool_of_a_source_is_held_to_what_registration_asks(
    build: Callable[[], Any], needle: str
) -> None:
    source = _Source(tools=[build()])
    with pytest.raises(ConfigurationError, match=needle):
        async with ToolExecutor(_registry(source)).run():
            pass


@pytest.mark.asyncio
async def test_a_tool_a_later_step_lists_is_validated_at_that_refresh() -> None:
    source = _Source(by_step=lambda step: [] if step == 0 else [_Tool("final_answer")])
    executor = ToolExecutor(_registry(source))
    async with executor.run():
        with pytest.raises(ConfigurationError, match="reserved"):
            await executor.refresh_tools(1)


# Collisions are refused.


@pytest.mark.asyncio
async def test_two_sources_under_one_name_are_refused_at_run_start() -> None:
    first = _Source("a", tools=[_Tool("twin")])
    second = _Source("b", tools=[_Tool("twin")])
    with pytest.raises(ConfigurationError) as caught:
        async with ToolExecutor(_registry(first, second)).run():
            pass
    assert "twin" in str(caught.value)
    assert "'a'" in str(caught.value) and "'b'" in str(caught.value)


@pytest.mark.asyncio
async def test_one_tool_listed_by_two_sources_is_still_a_collision() -> None:
    shared = _Tool("twin")
    with pytest.raises(ConfigurationError, match="twin"):
        async with ToolExecutor(
            _registry(_Source("a", tools=[shared]), _Source("b", tools=[shared]))
        ).run():
            pass


@pytest.mark.asyncio
async def test_a_source_under_a_registered_name_is_refused_at_run_start() -> None:
    registry = ToolRegistry()
    registry.register_tool(_Tool("twin"))
    registry.add_source(_Source("a", tools=[_Tool("twin")]))
    with pytest.raises(ConfigurationError) as caught:
        async with ToolExecutor(registry).run():
            pass
    assert "twin" in str(caught.value) and "registered" in str(caught.value)


@pytest.mark.asyncio
async def test_a_source_repeating_a_name_is_refused() -> None:
    source = _Source("a", tools=[_Tool("twin"), _Tool("twin")])
    with pytest.raises(ConfigurationError, match="'twin' twice"):
        async with ToolExecutor(_registry(source)).run():
            pass


@pytest.mark.asyncio
async def test_a_collision_is_refused_at_the_refresh_that_first_shows_it() -> None:
    first = _Source("a", tools=[_Tool("twin")])
    second = _Source("b", by_step=lambda step: [] if step < 2 else [_Tool("twin")])
    executor = ToolExecutor(_registry(first, second))
    async with executor.run():
        await executor.refresh_tools(1)
        with pytest.raises(ConfigurationError, match="twin"):
            await executor.refresh_tools(2)


@pytest.mark.asyncio
async def test_a_refused_refresh_leaves_the_view_as_it_was() -> None:
    kept = _Tool("kept")
    source = _Source(
        by_step=lambda step: [kept] if step == 0 else [_Tool("final_answer")]
    )
    registry = _registry(source)
    executor = ToolExecutor(registry)
    async with executor.run():
        with pytest.raises(ConfigurationError):
            await executor.refresh_tools(1)
        assert registry.get_all_tools() == {"kept": kept}


@pytest.mark.asyncio
async def test_registering_a_name_the_view_holds_is_refused() -> None:
    registry = _registry(_Source(tools=[_Tool("twin")]))
    async with ToolExecutor(registry).run():
        with pytest.raises(ConfigurationError, match="twin"):
            registry.register_tool(_Tool("twin"))


@pytest.mark.asyncio
async def test_a_group_cannot_tag_a_tool_of_a_source() -> None:
    tool = _Tool("from_source")
    registry = _registry(_Source(tools=[tool]))
    async with ToolExecutor(registry).run():
        with pytest.raises(ConfigurationError, match="from_source"):
            registry.register_group("g", [tool])


# Runs that overlap share one open source.


@pytest.mark.asyncio
async def test_overlapping_runs_share_one_open_and_one_close() -> None:
    source = _Source()
    registry = _registry(source)
    executor = ToolExecutor(registry)
    first_in, second_done = asyncio.Event(), asyncio.Event()

    async def first() -> None:
        async with executor.run():
            first_in.set()
            await second_done.wait()
            assert "close" not in source.calls

    async def second() -> None:
        await first_in.wait()
        async with executor.run():
            pass
        second_done.set()

    await asyncio.gather(first(), second())
    assert source.calls.count("open") == 1
    assert source.calls.count("close") == 1
    assert source.calls[-1] == "close"


@pytest.mark.asyncio
async def test_a_nested_run_does_not_close_the_source_under_the_run_around_it() -> None:
    source = _Source()
    executor = ToolExecutor(_registry(source))
    async with executor.run():
        async with executor.run():
            pass
        assert "close" not in source.calls
    assert source.calls.count("open") == 1
    assert source.calls.count("close") == 1


@pytest.mark.asyncio
async def test_one_source_on_two_registries_shares_one_bracket() -> None:
    source = _Source()
    one, two = ToolExecutor(_registry(source)), ToolExecutor(_registry(source))
    async with one.run():
        async with two.run():
            pass
        assert "close" not in source.calls
    assert source.calls.count("open") == 1
    assert source.calls.count("close") == 1


@pytest.mark.asyncio
async def test_a_run_that_joins_during_the_open_waits_for_it() -> None:
    release = asyncio.Event()
    entered = asyncio.Event()
    seen: List[bool] = []

    class _Slow(_Source):
        opened = False

        async def open(self, context: ToolSourceContext) -> None:
            self.calls.append("open")
            entered.set()
            await release.wait()
            self.opened = True

        async def tools(self, context: ToolSourceContext) -> Sequence[AbstractTool]:
            seen.append(self.opened)
            return ()

    source = _Slow()
    executor = ToolExecutor(_registry(source))

    async def run_once() -> None:
        async with executor.run():
            pass

    tasks = [asyncio.create_task(run_once()), asyncio.create_task(run_once())]
    await entered.wait()
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(*tasks)
    assert seen == [True, True]
    assert source.calls.count("open") == 1


@pytest.mark.asyncio
async def test_a_run_that_starts_during_the_close_opens_the_source_again() -> None:
    release = asyncio.Event()
    closing = asyncio.Event()

    class _SlowClose(_Source):
        async def close(self) -> None:
            self.calls.append("close")
            closing.set()
            await release.wait()
            self.calls.append("closed")

    source = _SlowClose()
    executor = ToolExecutor(_registry(source))

    async def run_once() -> None:
        async with executor.run():
            pass

    first = asyncio.create_task(run_once())
    await closing.wait()
    second = asyncio.create_task(run_once())
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(first, second)
    assert source.calls.index("closed") < source.calls.index("open", 1)
    assert source.calls.count("open") == 2


@pytest.mark.asyncio
async def test_a_later_run_opens_the_source_again() -> None:
    source = _Source()
    executor = ToolExecutor(_registry(source))
    async with executor.run():
        pass
    async with executor.run():
        pass
    assert [call for call in source.calls if call != "tools"] == [
        "open",
        "close",
        "open",
        "close",
    ]


@pytest.mark.asyncio
async def test_a_failed_open_is_tried_again_by_the_next_run() -> None:
    class _FailsOnce(_Source):
        async def open(self, context: ToolSourceContext) -> None:
            self.calls.append("open")
            if self.calls.count("open") == 1:
                raise MCPError("not yet")

    source = _FailsOnce()
    executor = ToolExecutor(_registry(source))
    with pytest.raises(MCPError):
        async with executor.run():
            pass
    async with executor.run():
        pass
    assert source.calls == ["open", "open", "tools", "close"]


def test_a_source_serves_a_second_event_loop() -> None:
    source = _Source()
    executor = ToolExecutor(_registry(source))

    async def overlapping() -> None:
        async def once() -> None:
            async with executor.run():
                await asyncio.sleep(0)

        await asyncio.gather(once(), once())

    asyncio.run(overlapping())
    asyncio.run(overlapping())
    assert source.calls.count("open") == 2
    assert source.calls.count("close") == 2


# on_run_start: once per tool instance per run id.


@pytest.mark.asyncio
async def test_a_later_run_with_the_same_id_starts_nothing_again() -> None:
    tool = _Tool("own")
    registry = ToolRegistry()
    registry.register_tool(tool)
    executor = ToolExecutor(registry)
    async with executor.run(run_id="r"):
        pass
    async with executor.run(run_id="r"):
        pass
    assert tool.run_ids == ["r"]


@pytest.mark.asyncio
async def test_a_nested_run_with_the_same_id_starts_nothing_again() -> None:
    tool = _Tool("own")
    registry = ToolRegistry()
    registry.register_tool(tool)
    executor = ToolExecutor(registry)
    async with executor.run(run_id="r"):
        async with executor.run(run_id="r"):
            pass
    assert tool.run_ids == ["r"]


@pytest.mark.asyncio
async def test_each_new_run_id_starts_the_tool_again() -> None:
    tool = _Tool("own")
    registry = ToolRegistry()
    registry.register_tool(tool)
    executor = ToolExecutor(registry)
    for run_id in ("a", "b"):
        async with executor.run(run_id=run_id):
            pass
    async with executor.run(run_id="a"):
        pass
    assert tool.run_ids == ["a", "b"]


@pytest.mark.asyncio
async def test_a_new_executor_starts_the_tool_again_under_the_same_id() -> None:
    tool = _Tool("own")
    registry = ToolRegistry()
    registry.register_tool(tool)
    for _ in range(2):
        async with ToolExecutor(registry).run(run_id="r"):
            pass
    assert tool.run_ids == ["r", "r"]


@pytest.mark.asyncio
async def test_a_tool_first_listed_at_a_later_step_starts_at_that_refresh() -> None:
    early, late = _Tool("early"), _Tool("late")
    source = _Source(by_step=lambda step: [early] if step < 3 else [early, late])
    executor = ToolExecutor(_registry(source))
    async with executor.run(run_id="r"):
        await executor.refresh_tools(1)
        assert late.run_ids == []
        await executor.refresh_tools(3)
        assert late.run_ids == ["r"]
        await executor.refresh_tools(4)
    assert early.run_ids == ["r"]
    assert late.run_ids == ["r"]


@pytest.mark.asyncio
async def test_a_tool_listed_again_after_a_gap_does_not_start_again() -> None:
    tool = _Tool("comes_and_goes")
    source = _Source(by_step=lambda step: [tool] if step != 1 else [])
    executor = ToolExecutor(_registry(source))
    async with executor.run(run_id="r"):
        await executor.refresh_tools(1)
        await executor.refresh_tools(2)
    assert tool.run_ids == ["r"]


@pytest.mark.asyncio
async def test_each_new_instance_under_one_name_starts_on_its_own() -> None:
    made: List[_Tool] = []

    def fresh(step: int) -> List[_Tool]:
        made.append(_Tool("same_name"))
        return [made[-1]]

    executor = ToolExecutor(_registry(_Source(by_step=fresh)))
    async with executor.run(run_id="r"):
        await executor.refresh_tools(1)
    assert [tool.run_ids for tool in made] == [["r"], ["r"]]


@pytest.mark.asyncio
async def test_a_tool_registered_during_a_run_starts_at_the_next_refresh() -> None:
    registry = ToolRegistry()
    executor = ToolExecutor(registry)
    tool = _Tool("late_registered")
    async with executor.run(run_id="r"):
        registry.register_tool(tool)
        assert tool.run_ids == []
        await executor.refresh_tools(1)
    assert tool.run_ids == ["r"]


@pytest.mark.asyncio
async def test_a_tool_registered_during_a_run_starts_at_its_first_dispatch() -> None:
    registry = ToolRegistry()
    executor = ToolExecutor(registry)
    tool = _Tool("late_registered")
    async with executor.run(run_id="r"):
        registry.register_tool(tool)
        for _ in range(2):
            (result,) = await executor.aexecute_batch(
                [Action(tool_name="late_registered", tool_input={"text": "hi"})]
            )
            assert result.succeeded, result.observation
            assert tool.run_ids == ["r"]
        await executor.refresh_tools(1)
    assert tool.run_ids == ["r"]


@pytest.mark.asyncio
async def test_calls_at_once_of_a_tool_registered_during_a_run_start_it_once_first() -> (
    None
):
    class _SlowStart(_Tool):
        def __init__(self, name: str) -> None:
            super().__init__(name)
            self.seen: List[List[str]] = []

        async def on_run_start(self, context: ToolRunContext) -> None:
            await asyncio.sleep(0.02)
            await super().on_run_start(context)

        async def acall(
            self, tool_input: _Input, context: ToolCallContext
        ) -> ToolOutput:
            self.seen.append(list(self.run_ids))
            return TextResult(result=tool_input.text)

    registry = ToolRegistry()
    executor = ToolExecutor(registry, parallel_read_only=True, max_parallel_tools=3)
    tool = _SlowStart("slow_start")
    async with executor.run(run_id="r"):
        registry.register_tool(tool)
        results = await asyncio.wait_for(
            executor.aexecute_batch(
                [
                    Action(tool_name="slow_start", tool_input={"text": text})
                    for text in ("a", "b", "c")
                ]
            ),
            5,
        )
    assert [result.observation for result in results] == ["a", "b", "c"]
    assert tool.run_ids == ["r"]
    assert tool.seen == [["r"], ["r"], ["r"]]


@pytest.mark.asyncio
async def test_two_runs_at_once_under_one_id_start_a_tool_once() -> None:
    tool = _Tool("own")
    registry = ToolRegistry()
    registry.register_tool(tool)
    executor = ToolExecutor(registry)

    async def run_once() -> None:
        async with executor.run(run_id="r"):
            await asyncio.sleep(0)

    await asyncio.gather(run_once(), run_once())
    assert tool.run_ids == ["r"]


@pytest.mark.asyncio
async def test_a_failed_start_is_tried_again_by_the_next_run_under_the_id() -> None:
    class _FailsOnce(_Tool):
        async def on_run_start(self, context: ToolRunContext) -> None:
            await super().on_run_start(context)
            if len(self.run_ids) == 1:
                raise ConfigurationError("not yet")

    tool = _FailsOnce("flaky")
    registry = ToolRegistry()
    registry.register_tool(tool)
    executor = ToolExecutor(registry)
    with pytest.raises(ConfigurationError):
        async with executor.run(run_id="r"):
            pass
    async with executor.run(run_id="r"):
        pass
    assert tool.run_ids == ["r", "r"]


@pytest.mark.asyncio
async def test_the_executor_forgets_the_oldest_run_ids_past_a_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("fairlib.core.tool_executor._REMEMBERED_RUNS", 2)
    tool = _Tool("own")
    registry = ToolRegistry()
    registry.register_tool(tool)
    executor = ToolExecutor(registry)
    for run_id in ("a", "b", "a", "c", "a"):
        async with executor.run(run_id=run_id):
            pass
    # a stays remembered by its later runs, and b is the one that drops out.
    assert tool.run_ids == ["a", "b", "c"]
    async with executor.run(run_id="b"):
        pass
    assert tool.run_ids == ["a", "b", "c", "b"]


@pytest.mark.asyncio
async def test_an_async_start_is_awaited_with_no_warning() -> None:
    tool = _Tool("own")
    registry = ToolRegistry()
    registry.register_tool(tool)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        async with ToolExecutor(registry).run(run_id="r"):
            pass
    assert tool.run_ids == ["r"]


@pytest.mark.asyncio
async def test_a_start_that_is_not_async_fails_the_run_naming_the_tool() -> None:
    class _Sync(_Tool):
        def on_run_start(self, context: ToolRunContext) -> None:  # pyright: ignore[reportIncompatibleMethodOverride]
            return None

    registry = ToolRegistry()
    registry.register_tool(_Sync("sync_start"))
    with pytest.raises(ToolInvocationError) as caught:
        async with ToolExecutor(registry).run():
            pass
    assert caught.value.tool_name == "sync_start"


# The agent loop refreshes before each step's planner call.


def _call(tool_name: str, text: str) -> str:
    return json.dumps(
        {
            "thought": "use it",
            "action": {"tool_name": tool_name, "tool_input": {"text": text}},
        }
    )


def _final(text: str) -> str:
    return json.dumps(
        {
            "thought": "done",
            "action": {"tool_name": "final_answer", "tool_input": {"text": text}},
        }
    )


def _agent(llm: ChatModel, registry: ToolRegistry) -> SimpleAgent:
    return SimpleAgent(
        llm,
        ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry),
        max_steps=5,
    )


@pytest.mark.asyncio
async def test_each_step_plans_over_the_tools_its_refresh_listed() -> None:
    first, second = _Tool("first_step_tool"), _Tool("second_step_tool")
    source = _Source(by_step=lambda step: [first] if step == 0 else [second])
    adapter = reply_adapter(
        _call("first_step_tool", "a"), _call("second_step_tool", "b"), _final("done")
    )
    llm = ChatModel(adapter)
    answer = await _agent(llm, _registry(source)).arun("go")
    assert answer == "done"
    assert "first_step_tool" in adapter.requests[0].messages[0].text
    assert "second_step_tool" not in adapter.requests[0].messages[0].text
    assert "second_step_tool" in adapter.requests[1].messages[0].text
    assert "first_step_tool" not in adapter.requests[1].messages[0].text
    assert first.run_ids and second.run_ids == first.run_ids
    assert [context.step for context in source.contexts] == [0, 0, 0, 1, 2]
    assert source.calls[-1] == "close"


@pytest.mark.asyncio
async def test_a_tool_listed_for_a_step_is_dispatched_in_that_step() -> None:
    answers: Dict[str, str] = {}

    class _Answers(_Tool):
        async def acall(
            self, tool_input: _Input, context: ToolCallContext
        ) -> ToolOutput:
            answers[self.name] = tool_input.text
            return TextResult(result=tool_input.text)

    source = _Source(
        by_step=lambda step: [_Answers("only_step_one")] if step == 1 else []
    )
    llm = reply_model(
        _call("missing", "x"), _call("only_step_one", "b"), _final("done")
    )
    await _agent(llm, _registry(source)).arun("go")
    assert answers == {"only_step_one": "b"}


@pytest.mark.asyncio
async def test_a_refused_refresh_in_a_later_step_ends_the_run_and_closes() -> None:
    source = _Source(by_step=lambda step: [] if step == 0 else [_Tool("final_answer")])
    llm = reply_model(_call("missing", "x"), _final("done"))
    with pytest.raises(ConfigurationError, match="reserved"):
        await _agent(llm, _registry(source)).arun("go")
    assert source.calls[-1] == "close"


@pytest.mark.asyncio
async def test_two_arun_calls_each_get_a_bracket_and_a_start() -> None:
    tool = _Tool("from_source")
    source = _Source(tools=[tool])
    llm = reply_model(_final("one"), _final("two"))
    agent = _agent(llm, _registry(source))
    await agent.arun("first")
    await agent.arun("second")
    assert source.calls.count("open") == 2
    assert source.calls.count("close") == 2
    assert len(set(tool.run_ids)) == 2


# A source's tools belong to the run that read them.


class _RunTool(_Tool):
    """Answers with the run it was listed for, and states it in its description."""

    def __init__(self, name: str, run_id: str) -> None:
        super().__init__(name)
        self.owner = run_id
        self.description = f"Listed for the run {run_id}."

    async def acall(self, tool_input: _Input, context: ToolCallContext) -> ToolOutput:
        return TextResult(result=self.owner)


class _PerRunSource(_Source):
    """Lists one object per run id, all under the name q."""

    def __init__(self, source_id: str = "per_run") -> None:
        super().__init__(source_id)
        self.by_run: Dict[str, _RunTool] = {}

    async def tools(self, context: ToolSourceContext) -> Sequence[AbstractTool]:
        self.contexts.append(context)
        return [self.by_run.setdefault(context.run_id, _RunTool("q", context.run_id))]


@pytest.mark.asyncio
async def test_overlapping_runs_each_resolve_their_own_object() -> None:
    source = _PerRunSource()
    registry = _registry(source)
    executor = ToolExecutor(registry)
    both_read = asyncio.Barrier(2)

    async def one(run_id: str) -> str:
        async with executor.run(run_id=run_id):
            await both_read.wait()
            assert registry.get_by_name("q") is source.by_run[run_id]
            assert registry.get_all_tools() == {"q": source.by_run[run_id]}
            assert registry.get(_RunTool) is source.by_run[run_id]
            return await executor.aexecute("q", {"text": "x"})

    assert await asyncio.gather(one("a"), one("b")) == ["a", "b"]


@pytest.mark.asyncio
async def test_a_refresh_changes_the_tools_of_its_own_run_only() -> None:
    early, late, other = _Tool("early"), _Tool("late"), _Tool("other")
    source = _Source(
        by_step=lambda step: [early] if step == 0 else [late] if step == 1 else [other]
    )
    registry = _registry(source)
    executor = ToolExecutor(registry)
    first_in, second_done = asyncio.Event(), asyncio.Event()

    async def first() -> None:
        async with executor.run(run_id="a"):
            first_in.set()
            await second_done.wait()
            assert list(registry.get_all_tools()) == ["early"]

    async def second() -> None:
        await first_in.wait()
        async with executor.run(run_id="b"):
            await executor.refresh_tools(1)
            assert list(registry.get_all_tools()) == ["late"]
        second_done.set()

    await asyncio.gather(first(), second())


@pytest.mark.asyncio
async def test_a_refused_refresh_leaves_another_run_alone() -> None:
    kept = _Tool("kept")
    source = _Source(
        by_step=lambda step: [kept] if step == 0 else [_Tool("final_answer")]
    )
    registry = _registry(source)
    executor = ToolExecutor(registry)
    first_in, second_done = asyncio.Event(), asyncio.Event()

    async def first() -> None:
        async with executor.run():
            first_in.set()
            await second_done.wait()
            assert registry.get_all_tools() == {"kept": kept}

    async def second() -> None:
        await first_in.wait()
        async with executor.run():
            with pytest.raises(ConfigurationError, match="reserved"):
                await executor.refresh_tools(1)
            assert registry.get_all_tools() == {"kept": kept}
        second_done.set()

    await asyncio.gather(first(), second())


def _lockstep(prompts: Dict[str, List[str]]) -> ChatModel:
    """A model holding each call until the other run reaches its own, keeping the prompts."""
    barrier = asyncio.Barrier(2)

    async def reply(request: ModelRequest) -> str:
        task = asyncio.current_task()
        assert task is not None
        mine = prompts[task.get_name()]
        mine.append(request.messages[0].text)
        await asyncio.wait_for(barrier.wait(), 5)
        return _call("q", "x") if len(mine) == 1 else _final("done")

    return ChatModel(
        FakeAdapter(reply, capabilities=fake_capabilities(streaming=False))
    )


@pytest.mark.asyncio
async def test_two_agents_over_one_registry_running_at_once_keep_their_tools_apart() -> (
    None
):
    dispatched: Dict[str, str] = {}
    run_of: Dict[str, str] = {}

    class _Recorded(_RunTool):
        async def acall(
            self, tool_input: _Input, context: ToolCallContext
        ) -> ToolOutput:
            task = asyncio.current_task()
            assert task is not None
            dispatched[task.get_name()] = self.owner
            return await super().acall(tool_input, context)

    class _Recording(_PerRunSource):
        async def tools(self, context: ToolSourceContext) -> Sequence[AbstractTool]:
            task = asyncio.current_task()
            assert task is not None
            run_of[task.get_name()] = context.run_id
            tool = _Recorded("q", context.run_id)
            return [self.by_run.setdefault(context.run_id, tool)]

    prompts: Dict[str, List[str]] = {"a": [], "b": []}
    llm = _lockstep(prompts)
    registry = _registry(_Recording())
    await asyncio.gather(
        *(
            asyncio.create_task(_agent(llm, registry).arun("go"), name=name)
            for name in "ab"
        )
    )
    assert run_of["a"] != run_of["b"]
    assert dispatched == run_of
    for mine, other in (("a", "b"), ("b", "a")):
        for prompt in prompts[mine]:
            assert run_of[mine] in prompt
            assert run_of[other] not in prompt


@pytest.mark.asyncio
async def test_outside_a_run_the_registry_reads_its_registered_tools_only() -> None:
    own, listed = _Tool("own"), _Tool("listed")
    registry = ToolRegistry()
    registry.register_tool(own)
    registry.add_source(_Source(tools=[listed]))
    in_run, leave = asyncio.Event(), asyncio.Event()

    async def a_run() -> None:
        async with ToolExecutor(registry).run():
            assert registry.get_all_tools() == {"listed": listed, "own": own}
            in_run.set()
            await leave.wait()

    task = asyncio.create_task(a_run())
    await in_run.wait()
    assert registry.get_all_tools() == {"own": own}
    leave.set()
    await task
    assert registry.get_all_tools() == {"own": own}
    assert registry.try_get(_Tool) is own
    with pytest.raises(ToolNotFoundError):
        registry.get_by_name("listed")


@pytest.mark.asyncio
async def test_after_the_run_closes_the_tools_of_its_source_are_gone() -> None:
    tool = _Tool("kept")
    registry = _registry(_Source(tools=[tool]))
    async with ToolExecutor(registry).run():
        assert registry.get_by_name("kept") is tool
    assert registry.get_all_tools() == {}
    assert registry.try_get(_Tool) is None


@pytest.mark.asyncio
async def test_a_task_that_outlives_its_run_reads_registered_tools_only() -> None:
    own, listed = _Tool("own"), _Tool("listed")
    registry = ToolRegistry()
    registry.register_tool(own)
    registry.add_source(_Source(tools=[listed]))
    run_closed = asyncio.Event()

    async def outliver() -> Dict[str, AbstractTool]:
        await run_closed.wait()
        return registry.get_all_tools()

    async with ToolExecutor(registry).run():
        task = asyncio.create_task(outliver())
    run_closed.set()
    assert await task == {"own": own}


@pytest.mark.asyncio
async def test_a_nested_worker_with_its_own_registry_and_the_same_source() -> None:
    source = _PerRunSource()
    manager_registry, worker_registry = _registry(source), _registry(source)
    manager = ToolExecutor(manager_registry)
    worker = ToolExecutor(worker_registry)
    async with manager.run(run_id="manager"):
        assert worker_registry.get_all_tools() == {}
        async with worker.run(run_id="worker"):
            assert worker_registry.get_by_name("q") is source.by_run["worker"]
            assert manager_registry.get_by_name("q") is source.by_run["manager"]
            assert await worker.aexecute("q", {"text": "x"}) == "worker"
            assert await manager.aexecute("q", {"text": "x"}) == "manager"
        assert worker_registry.get_all_tools() == {}
        assert manager_registry.get_by_name("q") is source.by_run["manager"]
    assert manager_registry.get_all_tools() == {}
    assert source.calls.count("open") == 1
    assert source.calls.count("close") == 1


@pytest.mark.asyncio
async def test_a_nested_run_on_one_registry_leaves_the_run_around_it_standing() -> None:
    source = _PerRunSource()
    registry = _registry(source)
    executor = ToolExecutor(registry)
    async with executor.run(run_id="outer"):
        async with executor.run(run_id="inner"):
            assert registry.get_by_name("q") is source.by_run["inner"]
        assert registry.get_by_name("q") is source.by_run["outer"]


@pytest.mark.asyncio
async def test_tasks_of_the_run_read_its_tools() -> None:
    source = _PerRunSource()
    registry = _registry(source)
    executor = ToolExecutor(registry)
    both_read = asyncio.Barrier(2)

    async def one(run_id: str) -> List[str]:
        async with executor.run(run_id=run_id):
            await both_read.wait()
            single = await asyncio.gather(
                executor.aexecute("q", {"text": "1"}),
                executor.aexecute("q", {"text": "2"}),
            )
            batch = await executor.aexecute_batch(
                [
                    Action(tool_name="q", tool_input={"text": "1"}),
                    Action(tool_name="q", tool_input={"text": "2"}),
                ]
            )
            return [*single, *(result.observation for result in batch)]

    answers = await asyncio.gather(one("a"), one("b"))
    assert answers == [["a"] * 4, ["b"] * 4]


@pytest.mark.asyncio
async def test_a_refresh_in_a_task_of_the_run_reaches_the_whole_run() -> None:
    early, late = _Tool("early"), _Tool("late")
    registry = _registry(_Source(by_step=lambda step: [early] if step == 0 else [late]))
    executor = ToolExecutor(registry)
    async with executor.run():
        await asyncio.create_task(executor.refresh_tools(1))
        assert list(registry.get_all_tools()) == ["late"]


@pytest.mark.asyncio
async def test_the_sources_of_a_registry_read_in_the_order_they_were_added() -> None:
    first, second = _Source("a"), _Source("b")
    registry = _registry(first, second)
    assert registry.sources == (first, second)
    assert ToolRegistry().sources == ()


@pytest.mark.asyncio
async def test_reading_sources_outside_their_hold_is_refused() -> None:
    registry = _registry(_Source())
    with pytest.raises(ConfigurationError, match="hold_sources"):
        await registry.read_sources(ToolSourceContext(run_id="r", step=0))


# A cancellation while a run waits to close its source.


async def _cancelled_while_waiting_to_close(cancels: int) -> _Source:
    """Cancel a run that left its body and waits on the lock of the source it holds last."""
    source = _Source()
    executor = ToolExecutor(_registry(source))
    entered, leave = asyncio.Event(), asyncio.Event()

    async def body() -> None:
        async with executor.run():
            entered.set()
            await leave.wait()

    task = asyncio.create_task(body())
    await entered.wait()
    hold = _HOLDS[id(source)]
    await hold.lock.acquire()
    leave.set()
    for _ in range(cancels):
        await asyncio.sleep(0)
        task.cancel()
    await asyncio.sleep(0)
    hold.lock.release()
    with pytest.raises(asyncio.CancelledError):
        await task
    return source


@pytest.mark.asyncio
@pytest.mark.parametrize("cancels", [1, 2], ids=["once", "twice"])
async def test_a_cancellation_waiting_to_close_still_closes_the_source(
    cancels: int,
) -> None:
    source = await _cancelled_while_waiting_to_close(cancels)
    assert source.calls[-1] == "close"
    assert id(source) not in _HOLDS


@pytest.mark.asyncio
async def test_the_next_run_opens_a_source_a_cancellation_closed() -> None:
    source = await _cancelled_while_waiting_to_close(1)
    async with ToolExecutor(_registry(source)).run():
        pass
    assert source.calls.count("open") == 2
    assert source.calls.count("close") == 2


@pytest.mark.asyncio
async def test_a_run_cancelled_behind_a_slow_open_does_not_wait_for_it() -> None:
    entered, release = asyncio.Event(), asyncio.Event()

    class _Slow(_Source):
        async def open(self, context: ToolSourceContext) -> None:
            self.calls.append("open")
            entered.set()
            await release.wait()

    source = _Slow()
    executor = ToolExecutor(_registry(source))

    async def run_once() -> None:
        async with executor.run():
            pass

    opening = asyncio.create_task(run_once())
    await entered.wait()
    waiting = asyncio.create_task(run_once())
    await asyncio.sleep(0)
    waiting.cancel()
    await asyncio.wait_for(asyncio.wait({waiting}), timeout=5)
    assert waiting.cancelled()
    release.set()
    await opening
    assert source.calls.count("open") == 1
    assert source.calls.count("close") == 1


# The public surface.


def test_the_root_exports_the_seam_and_not_what_it_replaces() -> None:
    assert fairlib.ToolSource is ToolSource
    assert fairlib.ToolSourceContext is ToolSourceContext
    for retired in ("MCPToolRegistry", "CompositeToolRegistry"):
        assert retired not in fairlib.__all__
        with pytest.raises(AttributeError):
            getattr(fairlib, retired)
    for name in ("ToolSource", "ToolSourceContext", "MCPToolSource"):
        assert name in fairlib.__all__


def test_the_root_exports_the_stdio_egress_declaration() -> None:
    from fairlib.core.tool_declarations import VERIFIED_NO_AGENT_SIDE_EGRESS

    assert "VERIFIED_NO_AGENT_SIDE_EGRESS" in fairlib.__all__
    assert fairlib.VERIFIED_NO_AGENT_SIDE_EGRESS is VERIFIED_NO_AGENT_SIDE_EGRESS


# Starting a tool once per run id.


@pytest.mark.asyncio
async def test_a_tool_a_source_adds_late_starts_once_per_run_id_where_it_appears() -> (
    None
):
    from fairlib.conformance.partners import MinimalToolSource

    early = _Tool("early")
    late = _Tool("late")
    registry = ToolRegistry()
    registry.register_tool(early)
    registry.add_source(MinimalToolSource((late,), from_step=3))
    executor = ToolExecutor(registry)
    started_at: List[int] = []
    for run_id in ("one", "two"):
        async with executor.run(run_id=run_id):
            assert early.run_ids[-1] == run_id
            for step in range(1, 6):
                before = len(late.run_ids)
                await executor.refresh_tools(step)
                if len(late.run_ids) > before:
                    started_at.append(step)
                if step >= 3:
                    (result,) = await executor.aexecute_batch(
                        [Action(tool_name="late", tool_input={"text": "hi"})]
                    )
                    assert result.succeeded, result.observation
    assert early.run_ids == ["one", "two"]
    assert late.run_ids == ["one", "two"]
    assert started_at == [3, 3]


@pytest.mark.asyncio
async def test_a_run_under_a_used_id_starts_no_tool_again() -> None:
    from fairlib.conformance.partners import MinimalToolSource

    late = _Tool("late")
    executor = ToolExecutor(_registry(MinimalToolSource((late,), from_step=3)))
    for _ in range(2):
        async with executor.run(run_id="same"):
            for step in range(1, 5):
                await executor.refresh_tools(step)
    assert late.run_ids == ["same"]


# A task that outlives its run.


@pytest.mark.asyncio
async def test_a_task_outliving_its_run_cannot_read_tools_back_into_it() -> None:
    tool = _Tool("from_source")
    source = _Source(tools=[tool])
    executor = ToolExecutor(_registry(source))
    ended = asyncio.Event()

    async def outlives() -> tuple:
        await ended.wait()
        try:
            await executor.refresh_tools(2)
        except ConfigurationError as exc:
            return exc, executor.tool_registry.get_all_tools()
        return None, executor.tool_registry.get_all_tools()

    task: Optional[asyncio.Task] = None
    try:
        async with executor.run(run_id="r"):
            assert "from_source" in executor.tool_registry.get_all_tools()
            task = asyncio.get_running_loop().create_task(outlives())
        calls_at_the_end = list(source.calls)
        ended.set()
        refusal, visible = await asyncio.wait_for(task, 5)
    finally:
        if task is not None:
            task.cancel()
    assert type(refusal) is ConfigurationError
    assert "ended" in str(refusal)
    assert visible == {}
    assert source.calls == calls_at_the_end
    assert tool.run_ids == ["r"]
