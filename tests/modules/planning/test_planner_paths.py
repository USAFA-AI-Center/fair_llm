# <NOT_REVIEWED>
"""The text planners' two call paths: constrained (the action schema) and text (one strict reader).

A call is constrained when planner.constrained_decoding is on, the model
declares response_schema and its response_schema_refusal gives no reason;
it then carries the action schema, adds no boundary stop and is read as
exactly one JSON object. Any other call takes the text path, which reads
the reply as one JSON object (SimpleReAct: its key-value envelope with one
JSON object as tool_input) and refuses anything else.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any, List, Optional

import pytest
from pydantic import BaseModel, ConfigDict, Field

import fairlib
from fairlib.core.errors import ConfigurationError, PlannerParseError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    ConstrainedDecodingDeclinedEvent,
    ModelStreamChunkEvent,
    ModelStreamStartEvent,
    PlannerParseErrorEvent,
    ReplyFormat,
    ToolCallPreEvent,
)
from fairlib.core.interfaces.tools import AbstractTool, SideEffect, TextResult
from fairlib.core.message import FinalAnswer, Message, ToolCallBatch
from fairlib.core.tool_input_schema import action_json_schema
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning import base_text_planner
from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner
from fairlib.modules.planning.streaming import (
    JsonFinalAnswerStreamFilter,
    KVFinalAnswerStreamFilter,
    final_answer_stream_filter,
)
from tests.modules.planning.scripted_model import ReplyModel, SchemaReplyModel


class _CalcInput(BaseModel):
    expression: str = Field(description="An arithmetic expression.")


class _Calc(AbstractTool):
    name = "calc"
    description = "Evaluates an expression."
    input_schema = _CalcInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: _CalcInput) -> TextResult:
        return TextResult(result=tool_input.expression)


class _NoInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Clock(AbstractTool):
    name = "clock"
    description = "Returns the time."
    input_schema = _NoInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: _NoInput) -> TextResult:
        return TextResult(result="noon")


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_tool(_Calc())
    registry.register_tool(_Clock())
    return registry


KINDS = ["simple_react", "react", "multi_action"]


def _planner(kind: str, llm: Any, **kwargs: Any) -> Any:
    kwargs.setdefault("stream", False)
    if kind == "simple_react":
        return SimpleReActPlanner(llm=llm, tool_registry=_registry(), **kwargs)
    if kind == "react":
        return ReActPlanner(llm=llm, tool_registry=_registry(), **kwargs)
    return MultiActionReActPlanner(
        llm=llm, tool_registry=_registry(), max_actions_per_turn=4, **kwargs
    )


def _json_reply(kind: str, tool_name: str, tool_input: Any) -> str:
    action = {"tool_name": tool_name, "tool_input": tool_input}
    if kind == "multi_action":
        return json.dumps({"thought": "t", "actions": [action]})
    return json.dumps({"thought": "t", "action": action})


def _kv_reply(tool_name: str, tool_input_text: str) -> str:
    return f"Thought: t\nAction:\ntool_name: {tool_name}\ntool_input: {tool_input_text}"


def _plan(planner: Any, bus: Optional[AgentEventBus] = None, step: int = 1) -> Any:
    if bus is not None:
        planner.bind_event_bus(bus)
    return asyncio.run(planner.aplan([], "go", step=step))


def _strict_reply(kind: str, tool_name: str, tool_input: Any) -> str:
    """The strict text a planner reads: KV for SimpleReAct, the JSON object for the others."""
    if kind == "simple_react":
        return _kv_reply(tool_name, json.dumps(tool_input))
    return _json_reply(kind, tool_name, tool_input)


# The constrained path.

_FENCE = "`" * 3


@pytest.mark.parametrize("kind", KINDS)
def test_a_constrained_call_carries_the_action_schema_and_no_boundary_stop(kind):
    model = SchemaReplyModel(_json_reply(kind, "calc", {"expression": "2+2"}))
    planner = _planner(kind, model)
    step = _plan(planner)
    (call,) = model.calls
    max_actions = 4 if kind == "multi_action" else None
    expected = action_json_schema(
        {"calc": _CalcInput, "clock": _NoInput}, max_actions=max_actions
    )
    assert call["response_schema"] == expected
    assert "\nObservation:" not in (call.get("stop") or [])
    assert isinstance(step, ToolCallBatch)
    assert step.actions[0].tool_input == {"expression": "2+2"}


@pytest.mark.parametrize("kind", KINDS)
def test_a_constrained_final_answer_is_the_text_of_its_object(kind):
    answer = "Line one.\nLine two."
    model = SchemaReplyModel(_json_reply(kind, "final_answer", {"text": answer}))
    step = _plan(_planner(kind, model))
    assert isinstance(step, FinalAnswer)
    assert step.text == answer


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "reply",
    [
        "Thought: t\nAction:\ntool_name: calc\ntool_input: 2+2",
        _FENCE + 'json\n{"thought": "t"}\n' + _FENCE,
        "trailing",
    ],
    ids=["key_value", "fence", "trailing_text"],
)
def test_a_constrained_reply_that_is_not_one_object_is_refused_unrepaired(kind, reply):
    valid = _json_reply(kind, "calc", {"expression": "1"})
    text = valid + " and more" if reply == "trailing" else reply
    model = SchemaReplyModel(text)
    with pytest.raises(PlannerParseError) as caught:
        _plan(_planner(kind, model))
    assert "exactly one JSON object" in str(caught.value)
    assert caught.value.raw_output == text


@pytest.mark.parametrize("kind", KINDS)
def test_a_constrained_reply_is_read_once_by_the_strict_reader(kind, monkeypatch):
    reads: List[str] = []
    original = base_text_planner.read_json_strict

    def counting(text: str) -> Any:
        reads.append(text)
        return original(text)

    monkeypatch.setattr(base_text_planner, "read_json_strict", counting)
    reply = _json_reply(kind, "calc", {"expression": "1"})
    _plan(_planner(kind, SchemaReplyModel(reply)))
    assert reads == [reply]


# The strict text path: the planner owns it.


@pytest.mark.parametrize("kind", KINDS)
def test_strict_reads_one_json_object_as_the_tool_input(kind):
    reply = _strict_reply(kind, "calc", {"expression": "3*3"})
    step = _plan(_planner(kind, ReplyModel(reply)))
    assert isinstance(step, ToolCallBatch)
    assert step.actions[0].tool_input == {"expression": "3*3"}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "tool_input",
    ["3*3", "expression=3*3", json.dumps({"expression": "3*3"})],
    ids=["bare_value", "field_text", "json_encoded_string"],
)
def test_strict_refuses_a_tool_input_that_is_not_one_object(kind, tool_input):
    if kind == "simple_react":
        # A JSON-encoded string is written in the key-value line as the
        # string literal a JSON planner's tool_input value would be.
        text = json.dumps(tool_input) if tool_input.startswith("{") else tool_input
        reply = _kv_reply("calc", text)
    else:
        reply = _json_reply(kind, "calc", tool_input)
    with pytest.raises(PlannerParseError) as caught:
        _plan(_planner(kind, ReplyModel(reply)))
    assert "calc" in str(caught.value)
    assert 'Example call: {"expression": "[expression]"}' in str(caught.value)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "raw",
    [
        '{"expression": "\\d+"}',
        '{"expression": "a\nb"}',
        '{"expression": "1", "expression": "2"}',
    ],
    ids=["invalid_escape", "raw_control_character", "repeated_key"],
)
def test_the_text_path_refuses_json_it_would_have_to_repair(kind, raw):
    if kind == "simple_react":
        reply = _kv_reply("calc", raw)
    else:
        action = '{"tool_name": "calc", "tool_input": ' + raw + "}"
        reply = (
            '{"thought": "t", "actions": [' + action + "]}"
            if kind == "multi_action"
            else '{"thought": "t", "action": ' + action + "}"
        )
    with pytest.raises(PlannerParseError):
        _plan(_planner(kind, ReplyModel(reply)))


@pytest.mark.parametrize("kind", ["simple_react", "react", "multi_action"])
@pytest.mark.parametrize("path", ["strict", "constrained"])
def test_text_after_the_final_answer_object_is_refused(kind, path):
    if kind == "simple_react" and path == "strict":
        reply = _kv_reply("final_answer", '{"text": "Paris"} and more')
    else:
        reply = _json_reply(kind, "final_answer", {"text": "Paris"}) + " and more"
    model = SchemaReplyModel(reply) if path == "constrained" else ReplyModel(reply)
    with pytest.raises(PlannerParseError):
        _plan(_planner(kind, model))


@pytest.mark.parametrize("kind", KINDS)
def test_strict_reads_the_final_answer_from_its_text_object(kind):
    reply = _strict_reply(kind, "final_answer", {"text": "Multi\nline"})
    step = _plan(_planner(kind, ReplyModel(reply)))
    assert step == FinalAnswer(text="Multi\nline")


@pytest.mark.parametrize("kind", KINDS)
def test_strict_refuses_a_string_final_answer(kind):
    if kind == "simple_react":
        reply = _kv_reply("final_answer", "Paris")
    else:
        reply = _json_reply(kind, "final_answer", "Paris")
    with pytest.raises(PlannerParseError) as caught:
        _plan(_planner(kind, ReplyModel(reply)))
    assert 'Example call: {"text": "[text]"}' in str(caught.value)


@pytest.mark.parametrize("kind", ["simple_react", "react"])
def test_strict_refuses_an_empty_input_to_a_required_field_tool(kind):
    if kind == "simple_react":
        reply = "Thought: t\nAction:\ntool_name: calc\ntool_input:"
    else:
        reply = _json_reply(kind, "calc", "")
    with pytest.raises(PlannerParseError):
        _plan(_planner(kind, ReplyModel(reply)))


def test_a_constrained_schema_requires_each_tools_required_fields():
    schema = action_json_schema({"calc": _CalcInput}, max_actions=None)
    assert schema["$defs"]["calc"]["required"] == ["expression"]
    member = schema["properties"]["action"]["anyOf"][0]
    assert member["required"] == ["tool_name", "tool_input"]


# A null or missing tool_input, per mode.


def _null_input_reply(kind: str, tool_name: str) -> str:
    if kind == "simple_react":
        return json.dumps(
            {"thought": "t", "action": {"tool_name": tool_name, "tool_input": None}}
        )
    return _json_reply(kind, tool_name, None)


@pytest.mark.parametrize("kind", KINDS)
def test_a_null_tool_input_is_refused_naming_it_for_a_tool_with_fields(kind):
    with pytest.raises(PlannerParseError) as caught:
        _plan(_planner(kind, ReplyModel(_null_input_reply(kind, "calc"))))
    message = str(caught.value)
    assert "has no tool_input" in message
    assert 'Example call: {"expression": "[expression]"}' in message
    assert "missing 'tool_name' or 'tool_input'" not in message


@pytest.mark.parametrize("kind", KINDS)
def test_strict_refuses_a_null_tool_input_even_for_a_tool_with_no_fields(kind):
    if kind == "simple_react":
        reply = _kv_reply("clock", "null")
    else:
        reply = _json_reply(kind, "clock", None)
    with pytest.raises(PlannerParseError) as caught:
        _plan(_planner(kind, ReplyModel(reply)))
    assert "has no tool_input" in str(caught.value)
    assert "Example call: {}" in str(caught.value)


def test_a_key_value_body_that_is_one_text_object_is_its_text():
    reply = _kv_reply("final_answer", '{"text": "Paris.\\nThe capital."}')
    step = _plan(_planner("simple_react", ReplyModel(reply)))
    assert step == FinalAnswer(text="Paris.\nThe capital.")


@pytest.mark.parametrize("kind", KINDS)
def test_the_switch_off_does_not_constrain_a_declaring_model(kind):
    model = SchemaReplyModel(_json_reply(kind, "calc", {"expression": "1"}))
    planner = _planner(kind, model, constrained_decoding=False)
    step = _plan(planner)
    assert "response_schema" not in model.calls[0]
    assert "\nObservation:" in model.calls[0]["stop"]
    assert isinstance(step, ToolCallBatch)


# The switches: keyword, setting, read time.


@pytest.mark.parametrize(
    ("keyword", "value"),
    [
        ("constrained_decoding", 1),
        ("constrained_decoding", "yes"),
    ],
)
def test_a_planner_keyword_of_the_wrong_kind_is_refused(keyword, value):
    with pytest.raises(ConfigurationError):
        _planner("react", None, **{keyword: value})


def test_the_keyword_beats_the_setting_and_none_follows_it(restore_settings_singleton):
    from fairlib.core.config import settings_overlay

    model = SchemaReplyModel(_json_reply("react", "calc", {"expression": "1"}))
    explicit = _planner("react", model, constrained_decoding=True)
    following = _planner("react", model)
    with settings_overlay({"planner.constrained_decoding": False}):
        assert explicit._call_path().constrained
        assert not following._call_path().constrained


def test_the_switch_is_read_per_call_and_stream_at_construction(
    restore_settings_singleton,
):
    from fairlib.core.config import settings_overlay

    model = SchemaReplyModel(_json_reply("react", "calc", {"expression": "1"}))
    planner = ReActPlanner(llm=model, tool_registry=_registry())
    assert planner._call_path().constrained
    with settings_overlay(
        {"planner.constrained_decoding": False, "streaming.enabled": True}
    ):
        assert not planner._call_path().constrained
        # stream was read when the planner was built.
        assert planner._stream is False


# A route that declines the schema.


@pytest.mark.parametrize("kind", KINDS)
def test_a_declining_route_takes_the_text_path_and_says_why(kind):
    model = SchemaReplyModel(
        _json_reply(kind, "calc", {"expression": "1"}),
        refusal="the keyword 'oneOf' at /x is not carried",
    )
    bus = AgentEventBus()
    events: List[ConstrainedDecodingDeclinedEvent] = []
    bus.subscribe(ConstrainedDecodingDeclinedEvent, events.append)
    step = _plan(_planner(kind, model), bus, step=3)
    assert "response_schema" not in model.calls[0]
    assert isinstance(step, ToolCallBatch)
    (event,) = events
    assert event.reason == "the keyword 'oneOf' at /x is not carried"
    assert (event.model_name, event.provider, event.step) == ("fake", "fake", 3)


def test_a_model_that_does_not_declare_the_option_fires_nothing():
    bus = AgentEventBus()
    events: List[Any] = []
    bus.subscribe(ConstrainedDecodingDeclinedEvent, events.append)
    _plan(_planner("react", ReplyModel(_json_reply("react", "clock", {}))), bus)
    assert events == []


def test_a_refusal_check_that_raises_is_a_configuration_error():
    class _Broken(SchemaReplyModel):
        def response_schema_refusal(self, schema: Any) -> Optional[str]:
            raise RuntimeError("boom")

    with pytest.raises(ConfigurationError) as caught:
        _plan(_planner("react", _Broken("{}")))
    assert "RuntimeError" in str(caught.value)


class _MutatingModel(SchemaReplyModel):
    """A model that changes the schema it is handed, in the refusal check and in the call."""

    def response_schema_refusal(self, schema: Any) -> Optional[str]:
        schema["$defs"] = {"changed": {"type": "string"}}
        return None

    def invoke(self, messages: Any, **kwargs: Any) -> Any:
        schema = kwargs.get("response_schema")
        reply = super().invoke(messages, **kwargs)
        self.calls[-1] = {
            **self.calls[-1],
            "response_schema": json.loads(json.dumps(schema)),
        }
        if isinstance(schema, dict):
            schema["properties"] = {}
        return reply


def test_a_model_that_changes_the_schema_it_is_handed_never_changes_the_planners():
    model = _MutatingModel(_json_reply("react", "clock", {}))
    planner = _planner("react", model)
    _plan(planner)
    _plan(planner)
    expected = action_json_schema(
        {name: tool.input_schema for name, tool in _registry().get_all_tools().items()},
        max_actions=None,
    )
    assert [call["response_schema"] for call in model.calls] == [expected, expected]


@pytest.mark.parametrize(
    ("refusal", "expected"),
    [("x" * 10_000, None), (5, "its refusal check returned int")],
    ids=["long", "not-text"],
)
def test_a_decline_reason_is_bounded_and_a_non_text_one_is_named_by_type(
    refusal, expected
):
    class _Declining(SchemaReplyModel):
        def response_schema_refusal(self, schema: Any) -> Any:
            return refusal

    bus = AgentEventBus()
    events: List[ConstrainedDecodingDeclinedEvent] = []
    bus.subscribe(ConstrainedDecodingDeclinedEvent, events.append)
    _plan(_planner("react", _Declining(_json_reply("react", "clock", {}))), bus)
    (event,) = events
    if expected is None:
        assert len(event.reason) <= base_text_planner._DECLINE_REASON_CHARS + 3
        assert event.reason.startswith("xxx")
    else:
        assert event.reason == expected


@pytest.mark.parametrize("declared", [set, list], ids=["set", "list"])
def test_options_declared_in_a_collection_that_is_not_a_frozenset_declare_nothing(
    declared,
):
    from fairlib.core.interfaces.llm import ModelCapabilities

    class _Loose(SchemaReplyModel):
        def get_model_capabilities(self) -> Any:
            record = object.__new__(ModelCapabilities)
            for field_name in ModelCapabilities.__dataclass_fields__:
                object.__setattr__(
                    record,
                    field_name,
                    getattr(super().get_model_capabilities(), field_name),
                )
            object.__setattr__(
                record,
                "generation_options",
                declared({"max_tokens", "response_schema"}),
            )
            return record

    bus = AgentEventBus()
    events: List[Any] = []
    bus.subscribe(ConstrainedDecodingDeclinedEvent, events.append)
    model = _Loose(_json_reply("react", "clock", {}))
    _plan(_planner("react", model), bus)
    assert "response_schema" not in model.calls[0]
    assert events == []


def test_a_refusal_check_that_raises_a_fairlib_error_propagates_it_unchanged():
    class _Typed(SchemaReplyModel):
        def response_schema_refusal(self, schema: Any) -> Optional[str]:
            raise PlannerParseError("typed refusal", raw_output="r")

    with pytest.raises(PlannerParseError, match="typed refusal") as caught:
        _plan(_planner("react", _Typed("{}")))
    assert caught.value.raw_output == "r"


def test_a_decline_with_no_bus_is_a_warning(caplog):
    import logging

    model = SchemaReplyModel(_json_reply("react", "clock", {}), refusal="no dialect")
    with caplog.at_level(logging.WARNING, logger=base_text_planner.logger.name):
        _plan(_planner("react", model))
    assert any(
        record.levelno == logging.WARNING and "no dialect" in record.getMessage()
        for record in caplog.records
    )


class _Echo(AbstractTool):
    name = "echo"
    description = "Echoes its text."
    input_schema = _CalcInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: _CalcInput) -> TextResult:
        return TextResult(result=tool_input.expression)


def _schema_over(registry: ToolRegistry) -> Any:
    return action_json_schema(
        {name: tool.input_schema for name, tool in registry.get_all_tools().items()},
        max_actions=None,
    )


def test_the_action_schema_follows_the_catalog_when_a_tool_is_registered_or_removed():
    model = SchemaReplyModel(_json_reply("react", "clock", {}))
    planner = _planner("react", model)
    _plan(planner)
    planner.tool_registry.register_tool(_Echo())
    _plan(planner)
    registry = ToolRegistry()
    registry.register_tool(_Clock())
    registry.register_tool(_Echo())
    planner.tool_registry = registry
    _plan(planner)
    schemas = [call["response_schema"] for call in model.calls]
    assert schemas[0] != schemas[1] != schemas[2]
    assert schemas[2] == _schema_over(registry)
    assert "echo" in json.dumps(schemas[1]) and "echo" in json.dumps(schemas[2])
    assert '"calc"' not in json.dumps(schemas[2])


def test_invalidating_the_prompt_cache_rebuilds_the_action_schema():
    model = SchemaReplyModel(_json_reply("react", "clock", {}))
    planner = _planner("react", model)
    _plan(planner)
    first = planner._schema_cache
    planner.invalidate_prompt_cache()
    _plan(planner)
    assert planner._schema_cache is not first
    assert model.calls[0]["response_schema"] == model.calls[1]["response_schema"]


class _OpenBagInput(BaseModel):
    model_config = ConfigDict(extra="allow")


class _OpenBag(AbstractTool):
    name = "open_bag"
    description = "Takes any keys."
    input_schema = _OpenBagInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: _OpenBagInput) -> TextResult:
        return TextResult(result="ok")


@pytest.mark.parametrize("route", ["openai", "anthropic"])
def test_an_open_bag_tool_on_a_closed_object_route_takes_the_text_path(route):
    from tests.modules.mal import test_response_schema_per_adapter as per_adapter

    adapter, sent, wire = getattr(per_adapter, f"_{route}")()
    registry = _registry()
    registry.register_tool(_OpenBag())
    planner = ReActPlanner(llm=adapter, tool_registry=registry, stream=False)
    bus = AgentEventBus()
    events: List[ConstrainedDecodingDeclinedEvent] = []
    bus.subscribe(ConstrainedDecodingDeclinedEvent, events.append)
    with pytest.raises(PlannerParseError):
        _plan(planner, bus)
    (event,) = events
    assert "open object" in event.reason
    assert sent()
    with pytest.raises(KeyError):
        wire()


@pytest.mark.parametrize("route", ["openai", "anthropic"])
def test_closed_tools_on_a_closed_object_route_carry_the_schema(route):
    from tests.modules.mal import test_response_schema_per_adapter as per_adapter

    adapter, sent, wire = getattr(per_adapter, f"_{route}")()
    planner = ReActPlanner(llm=adapter, tool_registry=_registry(), stream=False)
    bus = AgentEventBus()
    events: List[ConstrainedDecodingDeclinedEvent] = []
    bus.subscribe(ConstrainedDecodingDeclinedEvent, events.append)
    with pytest.raises(PlannerParseError):
        _plan(planner, bus)
    assert events == []
    assert wire()


# What each stream states, and the filter it gets.


def _streamed(kind: str, model: Any, **kwargs: Any) -> tuple:
    bus = AgentEventBus()
    starts: List[ModelStreamStartEvent] = []
    chunks: List[str] = []
    bus.subscribe(ModelStreamStartEvent, starts.append)
    bus.subscribe(ModelStreamChunkEvent, lambda event: chunks.append(event.text))
    planner = _planner(kind, model, stream=True, **kwargs)
    step = _plan(planner, bus)
    (start,) = starts
    return start, "".join(chunks), step


@pytest.mark.parametrize(
    ("kind", "constrained", "expected"),
    [
        ("simple_react", False, ReplyFormat.KEY_VALUE),
        ("simple_react", True, ReplyFormat.JSON_ACTION),
        ("react", False, ReplyFormat.JSON_ACTION),
        ("react", True, ReplyFormat.JSON_ACTION),
        ("multi_action", False, ReplyFormat.JSON_ACTION),
        ("multi_action", True, ReplyFormat.JSON_ACTION),
    ],
)
def test_each_planner_stream_states_its_reply_format(kind, constrained, expected):
    answer = {"text": "Hi.\nBye."}
    if kind == "simple_react" and not constrained:
        reply = _kv_reply("final_answer", json.dumps(answer))
    else:
        reply = _json_reply(kind, "final_answer", answer)
    model = SchemaReplyModel(reply)
    start, raw, step = _streamed(kind, model, constrained_decoding=constrained)
    assert start.reply_format is expected
    stream_filter = final_answer_stream_filter(start.reply_format)
    assert stream_filter is not None
    streamed = stream_filter.feed(raw) + stream_filter.finish()
    assert streamed == step.text == "Hi.\nBye."


def test_a_declined_call_states_the_text_format_it_used():
    model = SchemaReplyModel(_kv_reply("final_answer", '{"text": "ok"}'), refusal="no")
    start, _, _ = _streamed("simple_react", model)
    assert start.reply_format is ReplyFormat.KEY_VALUE


def test_a_stream_that_states_no_format_gets_no_filter():
    assert final_answer_stream_filter(None) is None
    assert isinstance(
        final_answer_stream_filter(ReplyFormat.KEY_VALUE), KVFinalAnswerStreamFilter
    )
    assert isinstance(
        final_answer_stream_filter(ReplyFormat.JSON_ACTION), JsonFinalAnswerStreamFilter
    )


# The settled text the constrained path leaves alone.

_SETTLED_DIGESTS = {
    "_ACTION_BOUNDARY_STOP": "a15fecbbb7ac3224dd592d8ab5ef36688a6b2ad3948ce7591a5db905806c53bf",
    "_CONTINUATION_PROMPT": "31973f590ec59bc25706edd95eabf3e4ffc02d8f0e63bb2da2ce366c8b447db6",
    "_with_boundary_stop": "fbdcd156e41e6645049d9994f4746694aab02b79ce7a5295a77166ad51c5f067",
    "_continuation_prompt": "ebfa4bdb0fa8ad6fe8da31abd3e35289afb218e64db57729f8d9883b58f6a427",
}


def test_the_boundary_stop_helper_and_the_continuation_are_unchanged():
    import ast

    source = inspect.getsource(base_text_planner)
    found = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name in _SETTLED_DIGESTS:
            found[node.name] = ast.get_source_segment(source, node)
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in _SETTLED_DIGESTS
        ):
            found[node.targets[0].id] = ast.get_source_segment(source, node)
    digests = {
        name: hashlib.sha256(str(text).encode()).hexdigest()
        for name, text in found.items()
    }
    assert digests == _SETTLED_DIGESTS


# Key-value labels: one source, folded without moving an offset.


def test_a_kv_thought_holding_a_character_whose_lowercase_is_longer_parses():
    thought = "\u0130stanbul \u0130zmir \u0130"
    reply = (
        f"Thought: {thought}\nAction:\ntool_name: calc\n"
        'tool_input: {"expression": "1+1"}'
    )
    step = _planner("simple_react", None)._parse_response(reply)
    assert step.thought.text == thought
    assert step.actions[0].tool_input == {"expression": "1+1"}


def test_a_kv_final_answer_after_such_a_thought_streams_what_the_parser_reads():
    reply = (
        "Thought: \u0130\u0130\u0130\nAction:\ntool_name: final_answer\n"
        'tool_input: {"text": "ok"}'
    )
    stream_filter = KVFinalAnswerStreamFilter()
    streamed = stream_filter.feed(reply) + stream_filter.finish()
    step = _planner("simple_react", None)._parse_response(reply)
    assert streamed == step.text == "ok"


def test_the_stream_filter_reads_the_parsers_own_labels():
    from fairlib.modules.planning import streaming
    from fairlib.modules.planning.simple_react_kv import SIMPLE_REACT_KV_LABELS

    assert (
        streaming._THOUGHT,
        streaming._ACTION,
        streaming._TOOL_NAME,
        streaming._TOOL_INPUT,
    ) == SIMPLE_REACT_KV_LABELS
    assert not hasattr(streaming, "_THOUGHT_RE")


@pytest.mark.parametrize(
    "reply",
    [
        'THOUGHT: t\nACTION:\nTOOL_NAME: final_answer\nTOOL_INPUT: {"text": "Shout"}',
        '  thought: t\n  action:\n  tool_name: final_answer\n  tool_input: {"text": "In"}',
        'Thought: t\nAction: tool_name: final_answer tool_input: {"text": "Same line"}',
    ],
)
def test_the_stream_filter_and_parser_agree_on_label_case_and_indent(reply):
    stream_filter = KVFinalAnswerStreamFilter()
    streamed = stream_filter.feed(reply) + stream_filter.finish()
    step = _planner("simple_react", None)._parse_response(reply)
    assert streamed == step.text


@pytest.mark.parametrize("kind", KINDS)
def test_strict_still_refuses_a_string_final_answer_tool_input(kind):
    reply = _json_reply(kind, "final_answer", '{"text": "42\\n72"}')
    with pytest.raises(PlannerParseError) as caught:
        _plan(_planner(kind, ReplyModel(reply)))
    assert "holding only the answer's text" in str(caught.value)


# A refused text-path reply: one typed parse error, one retry, no dispatch.


class _RecordingModel(SchemaReplyModel):
    """Returns its texts in order and keeps the messages of every call."""

    def __init__(self, *texts: str) -> None:
        super().__init__(*texts)
        self.requests: List[List[Message]] = []

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        self.requests.append(list(messages))
        return super().invoke(messages, **kwargs)


def _run_refused_then_answered(kind: str, refused: str, **planner_kwargs: Any) -> tuple:
    """Run an agent whose model writes refused, then a final answer; return what it saw."""
    answer = _strict_reply(kind, "final_answer", {"text": "done"})
    llm = _RecordingModel(refused, answer)
    bus = AgentEventBus()
    errors: List[PlannerParseErrorEvent] = []
    calls: List[ToolCallPreEvent] = []
    bus.subscribe(PlannerParseErrorEvent, errors.append)
    bus.subscribe(ToolCallPreEvent, calls.append)
    registry = _registry()
    planner = _planner(kind, llm, constrained_decoding=False, **planner_kwargs)
    planner.tool_registry = registry
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        events=bus,
    )
    result = asyncio.run(agent.arun("go"))
    return result, errors, calls, llm


def _field_text_reply(kind: str) -> str:
    if kind == "simple_react":
        return _kv_reply("calc", "expression=3*3")
    return _json_reply(kind, "calc", "expression=3*3")


@pytest.mark.parametrize("kind", KINDS)
def test_field_text_tool_input_is_refused_typed_and_retried_once_with_no_dispatch(kind):
    result, errors, calls, llm = _run_refused_then_answered(
        kind, _field_text_reply(kind)
    )
    assert result == "done"
    assert [(e.attempt, e.will_retry) for e in errors] == [(1, True)]
    assert calls == []
    assert len(llm.requests) == 2
    correction = llm.requests[1][-1].content
    assert 'Example call: {"expression": "[expression]"}' in str(correction)


# Readers fairlib does not have: nothing in fairlib defines, calls or
# imports one.
_REMOVED_READER_FUNCTIONS = frozenset(
    {
        "read_field_pairs",
        "_parse_kv_fallback",
        "_emit_or_log_kv_fallback",
        "load_json_with_degenerate_fallback",
        "try_load_leading_json_value",
        "emit_leading_json_recovered",
        "event_text",
        "json_string_literal_end",
        "sanitize_degenerate_output",
        "sanitizer_enabled_from_settings",
        "_lenient_tool_input",
        "_refuse_mixed_tool_input",
        "_is_final_answer_name",
        "_string_text_object",
        "_read_tool_input_fields",
        "_parse_strict",
        "_parse_text",
        "_parse_simplified_response",
        "_parse_json_response",
        "_resolved_tool_input_mode",
        "read_tool_input_text",
        "_text_input",
        "_text_refusal",
        "_single_text_target",
        "_takes_plain_text",
        "read_json_value",
        "json_string_literal_text",
        "_escape_mix",
    }
)
_REMOVED_READER_MODULES = frozenset(
    {
        "fairlib.modules.planning.kv_repair",
        "fairlib.modules.planning.json_recovery",
        "fairlib.modules.mal.degenerate_output",
    }
)


def _removed_reader_uses(path: Path) -> List[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    hits: List[str] = []
    for node in ast.walk(tree):
        name: Optional[str] = None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name = node.name
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                name = func.id
            elif isinstance(func, ast.Attribute):
                name = func.attr
        elif isinstance(node, ast.ImportFrom):
            if node.module in _REMOVED_READER_MODULES:
                hits.append(f"{path}:{node.lineno} imports {node.module}")
            names = [alias.name for alias in node.names]
            hits.extend(
                f"{path}:{node.lineno} imports {alias}"
                for alias in names
                if alias in _REMOVED_READER_FUNCTIONS
            )
        elif isinstance(node, ast.Import):
            hits.extend(
                f"{path}:{node.lineno} imports {alias.name}"
                for alias in node.names
                if alias.name in _REMOVED_READER_MODULES
            )
        if name in _REMOVED_READER_FUNCTIONS:
            hits.append(f"{path}:{getattr(node, 'lineno', 0)} names {name}")
    return hits


def test_no_fairlib_module_defines_calls_or_imports_a_removed_reader():
    root = Path(fairlib.__file__).parent
    hits = [
        hit for path in sorted(root.rglob("*.py")) for hit in _removed_reader_uses(path)
    ]
    assert hits == []


# The planner surface: no tool-input mode, no sanitizer, keyword-only routing.


def test_no_text_planner_takes_a_tool_input_mode_or_a_sanitizer_keyword():
    from fairlib.core.prompts.models import PromptContent

    for planner_class in (
        base_text_planner.BaseTextPlanner,
        SimpleReActPlanner,
        ReActPlanner,
        MultiActionReActPlanner,
    ):
        parameters = inspect.signature(planner_class.__init__).parameters
        assert "tool_input_mode" not in parameters, planner_class
        assert "sanitizer_enabled" not in parameters, planner_class
    assert "tool_input_mode" not in PromptContent.model_fields


@pytest.mark.parametrize(
    "build",
    [
        lambda llm, registry: ReActPlanner(llm, registry, None, None, "ollama"),
        lambda llm, registry: MultiActionReActPlanner(
            llm, registry, None, 4, None, "ollama"
        ),
    ],
    ids=["react", "multi_action"],
)
def test_a_positional_provider_or_stream_is_a_type_error(build):
    with pytest.raises(TypeError):
        build(ReplyModel("x"), _registry())


# The packaged settings read the text path strictly: each shape is refused
# typed and retried once, and nothing reaches the executor.


class _TextOnlyModel(ReplyModel):
    """Returns its texts in order (the last repeating) and declares no response_schema."""

    def __init__(self, *texts: str) -> None:
        super().__init__(texts[0])
        self.texts = list(texts)
        self.calls = 0

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        index = min(self.calls, len(self.texts) - 1)
        self.calls += 1
        return Message(role="assistant", content=self.texts[index])


_ACTION = {"tool_name": "calc", "tool_input": {"expression": "3*3"}}


def _object_reply(kind: str, action: Any = None) -> str:
    action = _ACTION if action is None else action
    if kind == "multi_action":
        return json.dumps({"thought": "t", "actions": [action]})
    return json.dumps({"thought": "t", "action": action})


def _refused_shape(kind: str, shape: str) -> str:
    one = json.dumps(_ACTION["tool_input"])
    if kind == "simple_react":
        head = "Thought: t\nAction:\ntool_name: calc\n"
        return {
            "fence": head + f"tool_input: {_FENCE}json\n{one}\n{_FENCE}",
            "extra_closing_brace": head + f"tool_input: {one}}}",
            "string_tool_input": head + "tool_input: 3*3",
            "missing_tool_input": "Thought: t\nAction:\ntool_name: calc",
            "text_before": head + f"tool_input: Here it is: {one}",
            "text_after": head + f"tool_input: {one}\nDone.",
            "second_action": head
            + f"tool_input: {one}\n"
            + head
            + f"tool_input: {one}",
            "raw_newline_in_a_string": head + 'tool_input: {"expression": "3\n*3"}',
        }[shape]
    whole = _object_reply(kind)
    return {
        "fence": f"{_FENCE}json\n{whole}\n{_FENCE}",
        "extra_closing_brace": whole + "}",
        "string_tool_input": _object_reply(
            kind, {"tool_name": "calc", "tool_input": "3*3"}
        ),
        "missing_tool_input": _object_reply(kind, {"tool_name": "calc"}),
        "text_before": "Here it is:\n" + whole,
        "text_after": whole + "\nDone.",
        "second_action": whole + "\n" + whole,
        "raw_newline_in_a_string": whole.replace('"thought": "t"', '"thought": "a\nb"'),
    }[shape]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "shape",
    [
        "fence",
        "extra_closing_brace",
        "string_tool_input",
        "missing_tool_input",
        "text_before",
        "text_after",
        "second_action",
        "raw_newline_in_a_string",
    ],
)
def test_the_packaged_settings_refuse_a_text_path_shape_typed_and_retry_once(
    kind, shape
):
    llm = _TextOnlyModel(
        _refused_shape(kind, shape),
        _strict_reply(kind, "final_answer", {"text": "done"}),
    )
    bus = AgentEventBus()
    errors: List[PlannerParseErrorEvent] = []
    calls: List[ToolCallPreEvent] = []
    bus.subscribe(PlannerParseErrorEvent, errors.append)
    bus.subscribe(ToolCallPreEvent, calls.append)
    registry = _registry()
    planner = _planner(kind, llm)
    planner.tool_registry = registry
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        events=bus,
    )
    assert asyncio.run(agent.arun("go")) == "done"
    assert [(e.attempt, e.will_retry) for e in errors] == [(1, True)]
    assert calls == []


def test_the_key_value_cap_bounds_the_simple_react_parse(restore_settings_singleton):
    import fairlib.core.config as config_mod
    from fairlib.modules.planning.simple_react_kv import match_simple_react_kv

    huge = ("Thought: x\n" * 20000) + 'Action:\ntool_name: t\ntool_input: {"a": 1}'
    assert match_simple_react_kv(huge) is not None
    config_mod.settings.limits.planner.max_kv_response_chars = 65536
    assert match_simple_react_kv(huge) is None
    with pytest.raises(PlannerParseError):
        _planner("simple_react", None)._parse_response(huge)


def test_no_planner_module_reads_through_the_repairing_decoder():
    repairing = {"safe_json_loads", "read_leading_json", "read_first_json_value"}
    hits = []
    planning = Path(fairlib.__file__).parent / "modules" / "planning"
    for path in sorted(planning.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                hits.extend(
                    f"{path.name}:{node.lineno} {alias.name}"
                    for alias in node.names
                    if alias.name in repairing
                )
    assert hits == []


# A reply that leaves an object open: the refusal counts its braces and
# quotes nothing the model wrote.

_UNCLOSED = {
    "react": (
        '{"thought": "zq-thought", "action": {"tool_name": "calc", '
        '"tool_input": {"expression": "zq-value"}}',
        "opens 3 '{' and closes 2",
    ),
    "multi_action": (
        '{"thought": "zq-thought", "actions": [{"tool_name": "calc", '
        '"tool_input": {"expression": "zq-value"}}]',
        "opens 3 '{' and closes 2",
    ),
    "simple_react": (
        'Thought: zq-thought\nAction:\ntool_name: calc\ntool_input: {"expression": "zq-value"',
        "opens 1 '{' and closes 0",
    ),
}


@pytest.mark.parametrize("kind", KINDS)
def test_an_unclosed_object_is_refused_naming_its_brace_counts(kind):
    reply, counts = _UNCLOSED[kind]
    with pytest.raises(PlannerParseError) as caught:
        _planner(kind, None)._parse_response(reply)
    message = str(caught.value)
    assert counts in message
    assert "zq-thought" not in message and "zq-value" not in message


def test_a_brace_inside_a_string_is_not_counted():
    reply = (
        '{"thought": "a { b", "action": {"tool_name": "calc", '
        '"tool_input": {"expression": "1"}}'
    )
    with pytest.raises(PlannerParseError) as caught:
        _planner("react", None)._parse_response(reply)
    assert "opens 3 '{' and closes 2" in str(caught.value)


@pytest.mark.parametrize(
    ("text", "counts"),
    [
        ('{"a": "\\"}", "b": {', (2, 0)),
        ('{"a": "x\\\\", "b": {', (2, 0)),
        ('{"a": "x\\\\\\"{", "b": {', (2, 0)),
        ('{"a": "\u00e9{\u4e2d}", "b": {', (2, 0)),
        ('{"a": {"b": 1}', (2, 1)),
        ('{"a": {"b": 1}}}', None),
        ('{"a": "{"}', None),
        ("", None),
    ],
    ids=[
        "escaped_quote_then_brace",
        "escaped_backslash_ends_the_string",
        "escaped_backslash_then_escaped_quote",
        "non_ascii_string",
        "one_left_open",
        "extra_closer",
        "balanced",
        "empty",
    ],
)
def test_the_brace_note_skips_strings_and_their_escapes(text, counts):
    note = base_text_planner.BaseTextPlanner._unclosed_object_note(text, "The reply")
    if counts is None:
        assert note == ""
    else:
        opens, closes = counts
        assert note == (
            f" The reply opens {opens} '{{' and closes {closes} '}}', so an "
            "object is left open; close every object it opens."
        )
