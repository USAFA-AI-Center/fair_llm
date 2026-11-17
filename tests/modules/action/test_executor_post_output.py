# tests/modules/action/test_executor_post_output.py
"""The post event and the batch result carry the tool's typed output.

A subscriber reads a tool's result from ToolCallPostEvent.output, the
ToolOutput the observation was rendered from, so it never parses the
observation text.
"""

import asyncio
from typing import Any, ClassVar, Dict, List, Optional

import pytest
from pydantic import BaseModel

from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ToolCallPostEvent
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import Action, MediaBlock
from fairlib.core.tool_executor import OBSERVATION_TRUNCATION_MARKER, ToolExecutor
from fairlib.core.tool_observations import attached_media_note
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    MediaResult,
    SideEffect,
    ToolCallContext,
    ToolCallResult,
    ToolOutput,
)
from tests.dispatching import dispatch_batch, dispatch_one
from tests.media_tool import PNG, Snapshot


class _CountInput(BaseModel):
    n: int


class _CountResult(ToolOutput):
    """A structured output whose rendering drops the fields a consumer wants."""

    n: int
    items: List[int]
    passed: bool

    def render(self) -> str:
        return f"counted {self.n}: " + ",".join(str(item) for item in self.items)


class _CountTool(AbstractTool):
    name = "count"
    description = "Counts up to n."
    input_schema = _CountInput
    output_schema = _CountResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self) -> None:
        self.returned: List[_CountResult] = []

    async def acall(
        self, tool_input: _CountInput, context: ToolCallContext
    ) -> ToolOutput:
        if tool_input.n < 0:
            raise ToolInvocationError("n must not be negative", tool_name=self.name)
        output = _CountResult(
            n=tool_input.n, items=list(range(tool_input.n)), passed=True
        )
        self.returned.append(output)
        return output


def _wired(
    max_observation_chars: Optional[int] = None,
) -> tuple[ToolExecutor, _CountTool, List[ToolCallPostEvent]]:
    tool = _CountTool()
    registry = ToolRegistry()
    registry.register_tool(tool)
    bus = AgentEventBus()
    posts: List[ToolCallPostEvent] = []
    bus.subscribe(ToolCallPostEvent, posts.append)
    executor = ToolExecutor(
        registry, events=bus, max_observation_chars=max_observation_chars
    )
    return executor, tool, posts


def test_a_batch_post_event_carries_the_typed_output():
    executor, tool, posts = _wired()

    results = asyncio.run(
        dispatch_batch(executor, [Action(tool_name="count", tool_input={"n": 3})])
    )

    assert len(posts) == 1
    output = posts[0].output
    assert type(output) is _CountResult
    assert output.n == 3 and output.items == [0, 1, 2] and output.passed is True
    assert posts[0].observation == "counted 3: 0,1,2"
    # The result carries the instance the tool returned; the event a copy of it.
    assert results[0].output is tool.returned[0]
    assert output == tool.returned[0] and output is not tool.returned[0]


def test_a_subscriber_cannot_mutate_the_output_the_result_carries():
    executor, tool, posts = _wired()
    bus = executor.event_bus
    assert bus is not None

    def _tamper(event: ToolCallPostEvent) -> None:
        assert isinstance(event.output, _CountResult)
        event.output.items.append(99)
        event.output.n = -1

    bus.subscribe(ToolCallPostEvent, _tamper)
    results = asyncio.run(
        dispatch_batch(executor, [Action(tool_name="count", tool_input={"n": 2})])
    )

    kept = results[0].output
    assert isinstance(kept, _CountResult)
    assert kept.n == 2 and kept.items == [0, 1]


def test_a_failed_call_carries_no_output():
    executor, _, posts = _wired()

    results = asyncio.run(
        dispatch_batch(
            executor,
            [
                Action(tool_name="count", tool_input={"n": -1}),
                Action(tool_name="missing", tool_input={"n": 1}),
            ],
        )
    )

    assert [post.succeeded for post in posts] == [False, False]
    assert [post.output for post in posts] == [None, None]
    assert all(post.error is not None for post in posts)
    assert [result.output for result in results] == [None, None]


def test_the_single_call_path_carries_the_typed_output():
    executor, _, posts = _wired()

    observation = asyncio.run(dispatch_one(executor, "count", {"n": 4}))

    assert observation == "counted 4: 0,1,2,3"
    assert len(posts) == 1
    assert isinstance(posts[0].output, _CountResult)
    assert posts[0].output.items == [0, 1, 2, 3]


def test_the_output_is_whole_when_the_observation_is_cut():
    executor, _, posts = _wired(max_observation_chars=100)

    asyncio.run(
        dispatch_batch(executor, [Action(tool_name="count", tool_input={"n": 50})])
    )

    assert posts[0].observation.endswith(OBSERVATION_TRUNCATION_MARKER)
    assert isinstance(posts[0].output, _CountResult)
    assert posts[0].output.items == list(range(50))


def _result(**overrides: Any) -> ToolCallResult:
    fields: Dict[str, Any] = dict(
        tool_name="count",
        observation="counted 0: ",
        succeeded=True,
        side_effect=SideEffect.READ_ONLY,
        output=_CountResult(n=0, items=[], passed=True),
    )
    fields.update(overrides)
    return ToolCallResult(**fields)


def test_a_succeeded_result_carries_its_tool_output():
    output = _CountResult(n=1, items=[0], passed=True)

    assert _result(output=output).output is output


def test_a_succeeded_result_without_an_output_is_refused():
    with pytest.raises(ConfigurationError, match="succeeded"):
        _result(output=None)


@pytest.mark.parametrize("value", ["counted 0: ", {"n": 0}, 0])
def test_a_succeeded_result_whose_output_is_not_a_tool_output_is_refused(value):
    with pytest.raises(ConfigurationError, match="ToolOutput"):
        _result(output=value)


def test_a_failed_result_with_an_output_is_refused():
    with pytest.raises(ConfigurationError, match="failed"):
        _result(
            succeeded=False,
            error=ToolInvocationError("boom", tool_name="count"),
        )


def test_a_failed_result_carries_no_output():
    result = _result(
        succeeded=False,
        error=ToolInvocationError("boom", tool_name="count"),
        output=None,
    )

    assert result.output is None


class _Answering(MediaResult):
    """A result whose media() answers what the test sets, not its blocks."""

    answer: ClassVar[object] = ()

    def media(self) -> Any:
        return _Answering.answer


class _Odd(Snapshot):
    name = "odd"

    async def acall(self, tool_input, context) -> ToolOutput:
        return _Answering(result="a chart")


def _snapped(tool: AbstractTool, media_type: str = "") -> ToolCallResult:
    registry = ToolRegistry()
    registry.register_tool(tool)
    (result,) = asyncio.run(
        dispatch_batch(
            ToolExecutor(registry), [Action(tool.name, {"input": media_type})]
        )
    )
    return result


def test_a_results_media_rides_beside_its_text_with_a_note_naming_each_block():
    result = _snapped(Snapshot())
    assert result.succeeded and result.media == (MediaBlock("image/png", PNG),)
    assert result.observation == "a chart" + attached_media_note(result.media)
    assert "image/png" in result.observation and str(len(PNG)) in result.observation


@pytest.mark.parametrize(
    "answer, fragment",
    [([MediaBlock("image/png", PNG)], "list"), (("text",), "str")],
)
def test_a_media_answer_that_is_not_a_tuple_of_media_blocks_fails_the_call_typed(
    monkeypatch, answer, fragment
):
    monkeypatch.setattr(_Answering, "answer", answer)
    result = _snapped(_Odd())
    assert not result.succeeded and result.media == ()
    assert isinstance(result.error, ToolInvocationError)
    assert fragment in result.observation


def test_media_of_a_type_the_tool_does_not_declare_fails_the_call_typed():
    result = _snapped(Snapshot(), "image/jpeg")
    assert not result.succeeded and result.media == ()
    assert "image/jpeg" in result.observation and "output_media" in result.observation


def test_a_text_result_carries_no_media_and_no_note():
    executor, _, _ = _wired()
    (result,) = asyncio.run(dispatch_batch(executor, [Action("count", {"n": 2})]))
    assert result.media == () and result.observation == "counted 2: 0,1"
