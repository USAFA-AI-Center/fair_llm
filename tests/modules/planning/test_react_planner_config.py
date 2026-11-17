# tests/modules/planning/test_react_planner_config.py
"""ReActPlanner's settings: the reply format and the per-turn action count.

Covers the constructor's refusals, the read-only properties, the defaults,
the reply shape each count reads, the constrained-path memory round trip of
each configuration, and the two arms of the stored-turn serializer: a tool
batch that is not JSON data is refused typed, and a FinalAnswer's text is
stored as json.dumps writes it.
"""

import asyncio
import datetime
import json

import pytest

from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError, PlannerParseError
from fairlib.core.events import Verdict
from fairlib.core.lifecycle_hooks import HookVeto, LifecycleHooks, PreModelHookContext
from fairlib.core.message import Action, FinalAnswer, Message, Thought, ToolCallBatch
from fairlib.modules.planning.react_planner import ReActPlanner, ReplyFormat
from tests.modules.planning.scripted_model import (
    _registry,
    reply_adapter,
    reply_model,
    schema_reply_model,
)

# The three configurations: name -> the keywords that select it.
CONFIGS = {
    "key_value": {"reply_format": ReplyFormat.KEY_VALUE},
    "json_action": {},
    "json_action_batch": {"max_actions_per_turn": 3},
}


def _model(path: str, text: str = ""):
    """The text-path model, or the constrained one (declares response_schema).

    Neither reports a usage, so a test compares a whole planned step.
    """
    if path == "constrained":
        return schema_reply_model(text)
    return ChatModel(reply_adapter(text))


def _planner(config: str, path: str, text: str = "") -> ReActPlanner:
    return ReActPlanner(
        _model(path, text),
        _registry(2),
        stream=False,
        constrained_decoding=True,
        **CONFIGS[config],
    )


# Refused configurations: refused at construction, before any model call.


@pytest.mark.parametrize(
    "count",
    [0, -1, True, 2.0, "2", None],
    ids=["0", "-1", "True", "2.0", "str", "None"],
)
def test_a_count_that_is_not_an_int_of_at_least_one_is_refused(count):
    adapter = reply_adapter("")
    model = ChatModel(adapter)
    with pytest.raises(ConfigurationError, match="max_actions_per_turn"):
        ReActPlanner(model, _registry(1), max_actions_per_turn=count)
    assert adapter.requests == []


@pytest.mark.parametrize(
    "reply_format",
    ["keyvalue", "KEY_VALUE", " key_value", None, 1],
    ids=["unknown", "name", "space", "None", "int"],
)
def test_a_reply_format_that_is_not_a_member_or_its_value_is_refused(reply_format):
    adapter = reply_adapter("")
    model = ChatModel(adapter)
    with pytest.raises(ConfigurationError, match="reply_format") as info:
        ReActPlanner(model, _registry(1), reply_format=reply_format)
    assert "'key_value' or 'json_action'" in str(info.value)
    assert adapter.requests == []


@pytest.mark.parametrize("member", list(ReplyFormat), ids=lambda member: member.value)
def test_a_reply_format_value_reads_as_its_member(member):
    planner = ReActPlanner(reply_model(), _registry(1), reply_format=member.value)
    assert planner.reply_format is member


def test_key_value_with_more_than_one_action_is_refused_naming_both():
    adapter = reply_adapter("")
    model = ChatModel(adapter)
    with pytest.raises(ConfigurationError) as info:
        ReActPlanner(
            model,
            _registry(1),
            reply_format=ReplyFormat.KEY_VALUE,
            max_actions_per_turn=2,
        )
    assert str(info.value) == (
        "ReActPlanner takes one action per turn in the key-value reply format: "
        "reply_format is ReplyFormat.KEY_VALUE and max_actions_per_turn is 2. "
        "Use ReplyFormat.JSON_ACTION for more than one action per turn."
    )
    assert adapter.requests == []


def test_key_value_at_one_action_is_accepted():
    planner = ReActPlanner(
        reply_model(""), _registry(1), reply_format=ReplyFormat.KEY_VALUE
    )
    assert planner.reply_format is ReplyFormat.KEY_VALUE
    assert planner.max_actions_per_turn == 1


# Defaults and the read-only settings.


def test_the_defaults_are_json_action_at_one_action():
    planner = ReActPlanner(reply_model(""), _registry(1))
    assert planner.reply_format is ReplyFormat.JSON_ACTION
    assert planner.max_actions_per_turn == 1


def test_the_reply_format_is_read_only():
    planner = ReActPlanner(reply_model(""), _registry(1))
    with pytest.raises(AttributeError):
        planner.reply_format = ReplyFormat.KEY_VALUE  # pyright: ignore[reportAttributeAccessIssue]
    assert planner.reply_format is ReplyFormat.JSON_ACTION


def test_the_count_is_read_only():
    planner = ReActPlanner(reply_model(""), _registry(1), max_actions_per_turn=4)
    with pytest.raises(AttributeError):
        planner.max_actions_per_turn = 2  # pyright: ignore[reportAttributeAccessIssue]
    assert planner.max_actions_per_turn == 4


# The reply shape each count reads.


def test_one_action_refuses_the_actions_array_stating_the_action_shape():
    reply = json.dumps(
        {
            "thought": "t",
            "actions": [{"tool_name": "tool_00", "tool_input": {"query": "q"}}],
        }
    )
    with pytest.raises(PlannerParseError) as info:
        asyncio.run(
            _planner("json_action", "text", reply).aplan(
                [Message.user("go")], Message.user("go"), step=0, generation_options={}
            )
        )
    text = str(info.value)
    assert '"action": {"tool_name"' in text
    assert '"actions"' not in text.split("of this shape")[1]


def test_a_batch_refuses_the_action_object_stating_the_actions_shape():
    reply = json.dumps(
        {
            "thought": "t",
            "action": {"tool_name": "tool_00", "tool_input": {"query": "q"}},
        }
    )
    with pytest.raises(PlannerParseError) as info:
        asyncio.run(
            _planner("json_action_batch", "text", reply).aplan(
                [Message.user("go")], Message.user("go"), step=0, generation_options={}
            )
        )
    assert '"actions": [{"tool_name"' in str(info.value)


@pytest.mark.parametrize("keyword", ["provider", "tool_input_mode", "sanitizer"])
def test_a_removed_planner_keyword_is_a_type_error(keyword):
    with pytest.raises(TypeError, match=keyword):
        ReActPlanner(reply_model(""), _registry(1), **{keyword: "x"})  # pyright: ignore[reportArgumentType]


# The constrained path: every configuration stores the JSON form, which
# reparses through the same planner to an equal step.


@pytest.mark.parametrize("config", list(CONFIGS))
@pytest.mark.parametrize(
    "step",
    [
        ToolCallBatch(
            thought=Thought(text="look"),
            actions=(Action(tool_name="tool_00", tool_input={"query": "q"}),),
        ),
        FinalAnswer(text="Paris.\nSecond line.", thought=Thought(text="done")),
    ],
    ids=["tool_step", "final_answer"],
)
def test_a_constrained_turn_is_stored_as_json_and_reparses(config, step):
    stored = _planner(config, "constrained").render_step(step)
    assert stored.text.startswith("{")
    planner = _planner(config, "constrained", stored.text)
    assert (
        asyncio.run(
            planner.aplan(
                [Message.user("go")], Message.user("go"), step=0, generation_options={}
            )
        )
        == step
    )


# The tool-batch arm: a step that is not JSON data is refused typed, in
# every configuration on both paths, and nothing is converted to text.


def _batch(thought: object, tool_input: object) -> ToolCallBatch:
    return ToolCallBatch(
        thought=Thought(text=thought),  # pyright: ignore[reportArgumentType]
        actions=(Action(tool_name="tool_00", tool_input=tool_input),),
    )


_NOT_JSON = {
    "thought_not_str": (
        _batch(7, {"query": "q"}),
        "the thought of the turn calling 'tool_00' is int, not a str",
    ),
    "set": (_batch("t", {"query": {1, 2}}), "$.query"),
    "datetime": (_batch("t", {"query": datetime.datetime(2026, 1, 1)}), "$.query"),
    "nan": (_batch("t", {"limit": float("nan")}), "$.limit"),
    "non_str_key": (
        _batch("t", {1: "x"}),
        "has a key of type int at $; JSON keys are str",
    ),
    "lone_surrogate": (_batch("t", {"query": "x\ud800y"}), "$.query"),
}


@pytest.mark.parametrize("config", list(CONFIGS))
@pytest.mark.parametrize("path", ["text", "constrained"])
@pytest.mark.parametrize("case", list(_NOT_JSON))
def test_a_tool_batch_that_is_not_json_data_is_refused_naming_the_tool(
    config, path, case
):
    step, part = _NOT_JSON[case]
    planner = _planner(config, path)
    with pytest.raises(ConfigurationError) as info:
        planner.render_step(step)
    assert type(info.value) is ConfigurationError
    text = str(info.value)
    assert "'tool_00'" in text
    assert part in text


@pytest.mark.parametrize("config", list(CONFIGS))
@pytest.mark.parametrize("path", ["text", "constrained"])
def test_a_tool_batch_over_the_planners_count_is_refused_naming_both(config, path):
    planner = _planner(config, path)
    count = planner.max_actions_per_turn
    step = ToolCallBatch(
        thought=Thought(text="t"),
        actions=tuple(
            Action(tool_name="tool_00", tool_input={"query": str(index)})
            for index in range(count + 1)
        ),
    )
    with pytest.raises(ConfigurationError) as info:
        planner.render_step(step)
    assert type(info.value) is ConfigurationError
    assert str(info.value) == (
        f"ReActPlanner: the turn holds {count + 1} tool calls and this "
        f"planner's max_actions_per_turn is {count}, so the turn cannot be "
        "stored."
    )


@pytest.mark.parametrize("config", list(CONFIGS))
def test_a_tool_batch_at_the_planners_count_is_stored_whole(config):
    count = _planner(config, "text").max_actions_per_turn
    step = ToolCallBatch(
        thought=Thought(text="t"),
        actions=tuple(
            Action(tool_name="tool_00", tool_input={"query": str(index)})
            for index in range(count)
        ),
    )
    stored = _planner(config, "text").render_step(step).text
    planner = _planner(config, "text", stored)
    assert (
        asyncio.run(
            planner.aplan(
                [Message.user("go")], Message.user("go"), step=0, generation_options={}
            )
        )
        == step
    )


# The FinalAnswer arm: a text or thought text that is not a str is refused;
# any str is stored as json.dumps writes it, a lone surrogate as its escape.


@pytest.mark.parametrize("config", list(CONFIGS))
@pytest.mark.parametrize("path", ["text", "constrained"])
@pytest.mark.parametrize(
    "step, what",
    [
        (FinalAnswer(text=123), "text"),  # pyright: ignore[reportArgumentType]
        (FinalAnswer(text="x", thought=Thought(text=123)), "thought"),  # pyright: ignore[reportArgumentType]
    ],
)
def test_a_final_answer_whose_text_or_thought_is_not_a_str_is_refused(
    config, path, step, what
):
    planner = _planner(config, path)
    with pytest.raises(ConfigurationError) as info:
        planner.render_step(step)
    assert type(info.value) is ConfigurationError
    assert f"final_answer step's {what} is int" in str(info.value)


@pytest.mark.parametrize("config", list(CONFIGS))
@pytest.mark.parametrize("path", ["text", "constrained"])
def test_a_final_answer_holding_a_lone_surrogate_is_stored_escaped(config, path):
    planner = _planner(config, path)
    stored = planner.render_step(FinalAnswer(text="x\ud800y"))
    assert '{"text": "x\\ud800y"}' in stored.text
    stored.text.encode("ascii")


# The two framework callers that build a FinalAnswer of their own.


def _agent(llm, config):
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.modules.agent.simple_agent import SimpleAgent

    registry = _registry(1)
    planner = ReActPlanner(
        llm, registry, stream=False, constrained_decoding=False, **CONFIGS[config]
    )
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry),
    )


def _final_answer_reply(config: str, text: str) -> str:
    action = {"tool_name": "final_answer", "tool_input": {"text": text}}
    if config == "json_action_batch":
        return json.dumps({"thought": "t", "actions": [action]})
    return json.dumps({"thought": "t", "action": action})


@pytest.mark.parametrize("config", list(CONFIGS))
def test_an_approved_rewrite_holding_a_lone_surrogate_is_returned_and_stored_escaped(
    config,
):
    first = _final_answer_reply(config, "draft")
    rewrite = "Approved x\ud800y"
    agent = _agent(reply_model(first, rewrite), config)

    async def validator(text: str) -> Verdict:
        return Verdict.approve() if text == rewrite else Verdict.reject("Rewrite it.")

    answer = asyncio.run(agent.arun("go", validator=validator))
    assert answer == rewrite
    stored = agent.transcript.messages[-1]
    assert '{"text": "Approved x\\ud800y"}' in stored.text


@pytest.mark.parametrize("config", list(CONFIGS))
def test_a_hook_block_holding_a_lone_surrogate_ends_the_run_and_is_stored_escaped(
    config,
):
    async def block(context: PreModelHookContext) -> HookVeto:
        return HookVeto("Blocked x\ud800y")

    adapter = reply_adapter("unused")
    agent = _agent(ChatModel(adapter), config)
    answer = asyncio.run(
        agent.arun("go", lifecycle_hooks=LifecycleHooks(pre_model=block))
    )
    assert isinstance(answer, str) and "Blocked x\ud800y" in answer
    assert adapter.requests == []
    stored = agent.transcript.messages[-1]
    assert "x\\ud800y" in stored.text
