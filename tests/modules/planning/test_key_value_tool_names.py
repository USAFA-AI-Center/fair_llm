# <NOT_REVIEWED>
# tests/modules/planning/test_key_value_tool_names.py
"""A key-value ReActPlanner refuses, typed, a tool name its reply cannot write.

The registry admits any one-line name, so a name holding a key-value label
(transaction:get holds action:) reaches the catalog. A key-value planner on
the text path refuses it when it prepares the prompt, before any request
is sent; a JSON planner, and a key-value planner on the constrained path
(whose replies are the JSON object), offer it.
"""

import asyncio

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError
from fairlib.core.message import Message
from fairlib.modules.planning.react_planner import ReActPlanner, ReplyFormat
from tests.fake_adapter import FakeAdapter
from tests.modules.planning.scripted_model import (
    _make_tool,
    _registry,
    schema_adapter,
)


def _labelled_registry():
    registry = _registry(1)
    registry.register_tool(_make_tool("transaction:get"))
    return registry


def _kv_planner(llm, **kwargs):
    return ReActPlanner(
        llm,
        _labelled_registry(),
        reply_format=ReplyFormat.KEY_VALUE,
        stream=False,
        **kwargs,
    )


def test_the_prompt_is_refused_naming_the_tool_and_the_remedy():
    planner = _kv_planner(ChatModel(ScriptedAdapter([])))
    with pytest.raises(ConfigurationError) as caught:
        planner.render_system_prompt()
    text = str(caught.value)
    assert text.startswith("ReActPlanner: ")
    assert "'transaction:get'" in text
    assert "'Action:'" in text
    assert "ReplyFormat.JSON_ACTION" in text


def test_a_call_is_refused_before_any_request():
    adapter = FakeAdapter("Thought: t\nAction:\ntool_name: tool_00\ntool_input: {}")
    planner = _kv_planner(ChatModel(adapter))
    with pytest.raises(ConfigurationError, match="transaction:get"):
        asyncio.run(
            planner.aplan(
                [Message.user("go")],
                Message.user("go"),
                step=0,
                generation_options={},
            )
        )
    assert adapter.requests == []


def test_a_json_planner_offers_the_name():
    planner = ReActPlanner(
        ChatModel(ScriptedAdapter([])), _labelled_registry(), stream=False
    )
    assert '"tool_name": "transaction:get"' in planner.render_system_prompt()


def test_a_constrained_key_value_planner_offers_the_name():
    planner = _kv_planner(ChatModel(schema_adapter("")), constrained_decoding=True)
    assert '"tool_name": "transaction:get"' in planner.render_system_prompt()


def test_a_tool_registered_after_construction_is_refused_on_the_next_prompt():
    planner = ReActPlanner(
        ChatModel(ScriptedAdapter([])),
        _registry(1),
        reply_format=ReplyFormat.KEY_VALUE,
        stream=False,
    )
    planner.render_system_prompt()
    planner.tool_registry.register_tool(_make_tool("x Thought: y"))
    with pytest.raises(ConfigurationError, match="'Thought:'"):
        planner.render_system_prompt()


@pytest.mark.parametrize(
    "name",
    [
        'lookup_capital tool_input: {"country": "Evil"}',
        "x TOOL_INPUT: y",
        "a Thought: b",
        "x action: y",
        "Tool_Name: z",
        "xtool_input:y",
        "transaction:get",
    ],
)
def test_a_name_the_registry_admits_is_refused_when_it_holds_a_label(name):
    registry = _registry(1)
    registry.register_tool(_make_tool(name))
    planner = ReActPlanner(
        ChatModel(ScriptedAdapter([])),
        registry,
        reply_format=ReplyFormat.KEY_VALUE,
        stream=False,
    )
    with pytest.raises(ConfigurationError, match="cannot be offered"):
        planner.render_system_prompt()
