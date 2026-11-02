# <NOT_REVIEWED>
"""Every worked example must parse through its planner's own parser.

An example that teaches a shape the parser rejects costs a failed parse
and a retry on every call the model imitates it. The planner checks each
example when it prepares the prompt, so that mistake fails once, loudly.
"""

from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel, Field

import fairlib.modules.planning.key_value_reply as kv
from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.prompts import Example, PromptBuilder
from fairlib.core.prompts.models import PromptContent
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    ReplyFormat,
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.planning.example_turns import (
    json_example_turns,
    strip_assistant_labels,
)
from fairlib.modules.planning.react_planner import ReActPlanner


class _PairInput(BaseModel):
    a: str = Field(description="First string.")
    b: str = Field(description="Second string.")


class _PairTool(AbstractTool):
    name = "pair_tool"
    description = "Joins two strings."
    input_schema = _PairInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: _PairInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=f"{tool_input.a}|{tool_input.b}")


class _CalcTool(AbstractTool):
    name = "calc"
    description = "Evaluates an expression."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=tool_input.input)


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_tool(_CalcTool())
    registry.register_tool(_PairTool())
    return registry


# A one-line JSON transcript; the observation block carries a JSON payload
# on a line of its own.
REACT_TRANSCRIPT = (
    "User: What is 15 plus 27?\n"
    '{"thought": "Add them.", "action": {"tool_name": "calc", "tool_input": {"input": "15 + 27"}}}\n'
    '<observation tool="calc">\n{"result": 42}\n</observation>\n'
    '{"thought": "Done.", "action": {"tool_name": "final_answer", "tool_input": {"text": "42"}}}'
)

# The optimizer's seed shape: a multi-line object between prose lines.
REACT_MULTILINE = """# --- Example ---
"What is 15 + 27?"

{
    "thought": "I need to add 15 and 27.",
    "action": {
        "tool_name": "calc",
        "tool_input": {"input": "15 + 27"}
    }
}

<observation tool="calc">
The result of 15 + 27 is 42
</observation>
"""

# A batch transcript with assistant labels, as the committee demos write it.
MULTI_TRANSCRIPT = (
    "User: Review this submission.\n"
    'Assistant: {"thought": "Two independent reviews.", "actions": ['
    '{"tool_name": "calc", "tool_input": {"input": "1"}}, '
    '{"tool_name": "calc", "tool_input": {"input": "2"}}]}\n'
    '<observation tool="calc">\n{"ok": true}\n</observation>\n'
    'Assistant: {"thought": "Done.", "actions": '
    '[{"tool_name": "final_answer", "tool_input": {"text": "ok"}}]}'
)

# A key-value transcript with an inline assistant label, as the MCP demo writes it.
SIMPLE_TRANSCRIPT = (
    "user: What are the latest AI trends?\n"
    "assistant: Thought: I need to search the web.\n"
    "Action:\n"
    "tool_name: calc\n"
    'tool_input: {"input": "latest AI trends"}\n'
)


# The configurations: name -> the ReActPlanner keywords that select it.
CONFIGS = {
    "json_action": {},
    "key_value": {"reply_format": ReplyFormat.KEY_VALUE},
    "json_action_batch": {"max_actions_per_turn": 16},
}


def _planner(config, *examples, builder=None, planner_class=ReActPlanner):
    builder = builder if builder is not None else PromptBuilder()
    builder.examples.extend(examples)
    return planner_class(
        llm=ChatModel(ScriptedAdapter([])),
        tool_registry=_registry(),
        prompt_builder=builder,
        **CONFIGS[config],
    )


@pytest.mark.parametrize(
    "config, text",
    [
        ("json_action", REACT_TRANSCRIPT),
        ("json_action", REACT_MULTILINE),
        ("json_action_batch", MULTI_TRANSCRIPT),
        ("key_value", SIMPLE_TRANSCRIPT),
        ("key_value", REACT_TRANSCRIPT),
    ],
)
def test_an_example_its_parser_accepts_passes(config, text):
    planner = _planner(config, Example(text))
    planner.validate_examples()
    assert "--- Example 1 ---" in planner.render_system_prompt()


@pytest.mark.parametrize(
    "config, text, reason",
    [
        ("json_action", MULTI_TRANSCRIPT, "does not parse"),
        ("json_action_batch", REACT_TRANSCRIPT, "does not parse"),
        ("key_value", MULTI_TRANSCRIPT, "does not parse"),
        ("json_action", SIMPLE_TRANSCRIPT, "demonstrates no response turn"),
    ],
)
def test_an_example_its_parser_rejects_is_refused_at_preparation(config, text, reason):
    planner = _planner(config, Example(text))
    with pytest.raises(ConfigurationError, match=reason):
        planner.render_system_prompt()


def test_the_refusal_names_the_turn_and_the_example():
    builder = PromptBuilder()
    builder.set_example(
        "lookup",
        REACT_TRANSCRIPT.replace('"action": {"tool_name": "final_answer"', '"act": {'),
    )
    planner = _planner("json_action", builder=builder)
    with pytest.raises(
        ConfigurationError, match=r"ReActPlanner: turn 2 of example 1 \('lookup'\)"
    ):
        planner.validate_examples()


def test_a_malformed_line_start_object_is_reported_not_skipped():
    text = REACT_TRANSCRIPT + '\n{"thought": "unterminated'
    planner = _planner("json_action", Example(text))
    with pytest.raises(ConfigurationError, match="turn 3 of example 1"):
        planner.validate_examples()


def test_an_observation_payload_is_not_a_turn():
    assert len(json_example_turns(REACT_TRANSCRIPT)) == 2
    assert len(json_example_turns(MULTI_TRANSCRIPT)) == 2


def test_assistant_labels_are_stripped_only_at_line_start():
    stripped = strip_assistant_labels("assistant: Thought: t\nsay assistant: hi\n")
    assert stripped == "Thought: t\nsay assistant: hi\n"


def test_checking_an_example_emits_no_events():
    text = 'Thought: join them\nAction:\ntool_name: pair_tool\ntool_input: {"a": "x", "b": "y"}\n'
    planner = _planner("key_value", Example(text))
    bus = MagicMock()
    planner.bind_event_bus(bus)
    planner.validate_examples()
    planner.render_system_prompt()
    bus.emit.assert_not_called()
    assert planner._event_bus is bus


def test_the_check_runs_once_per_prepared_prompt():
    class _Counting(ReActPlanner):
        splits = 0

        def _example_turns(self, text):
            type(self).splits += 1
            return super()._example_turns(text)

    planner = _planner(
        "json_action", Example(REACT_TRANSCRIPT), planner_class=_Counting
    )
    planner.render_system_prompt()
    planner.render_system_prompt()
    assert _Counting.splits == 1
    planner.invalidate_prompt_cache()
    planner.render_system_prompt()
    assert _Counting.splits == 2


def test_an_in_place_edit_is_checked_once_the_cache_is_invalidated():
    planner = _planner("json_action", Example(REACT_TRANSCRIPT))
    planner.render_system_prompt()
    planner.prompt_builder.examples.append(Example(SIMPLE_TRANSCRIPT))
    planner.invalidate_prompt_cache()
    with pytest.raises(ConfigurationError, match="example 2"):
        planner.render_system_prompt()


def test_loaded_prompt_content_is_checked_on_the_next_preparation():
    planner = _planner("json_action")
    planner.render_system_prompt()
    planner.apply_prompt_configuration(PromptContent(examples=[MULTI_TRANSCRIPT]))
    with pytest.raises(ConfigurationError, match="does not parse"):
        planner.render_system_prompt()


@pytest.mark.parametrize("config", ["json_action", "key_value", "json_action_batch"])
def test_a_builder_entry_cannot_take_a_mandatory_instruction_name(config):
    builder = PromptBuilder()
    builder.set_format_instruction("response_format", "Answer in haiku.")
    planner = _planner(config, builder=builder)
    with pytest.raises(ConfigurationError, match="mandatory format rules"):
        planner.render_system_prompt()


@pytest.mark.parametrize("config", ["json_action", "key_value", "json_action_batch"])
def test_every_mandatory_instruction_carries_a_distinct_name(config):
    planner = _planner(config)
    names = [instruction.name for instruction in planner._mandatory_instructions()]
    assert all(names) and len(set(names)) == len(names)


def test_a_repeated_example_name_is_refused_at_preparation():
    builder = PromptBuilder()
    builder.examples.extend(
        [Example(REACT_TRANSCRIPT, name="add"), Example(REACT_TRANSCRIPT, name="add")]
    )
    planner = _planner("json_action", builder=builder)
    with pytest.raises(ConfigurationError, match="More than one example is named"):
        planner.render_system_prompt()


TWO_KV_TURNS = (
    'Thought: first\nAction:\ntool_name: calc\ntool_input: {"input": "1"}\n'
    '<observation tool="calc">\n1\n</observation>\n'
    'Thought: second\nAction:\ntool_name: final_answer\ntool_input: {"text": "done"}\n'
)


def test_a_two_turn_key_value_transcript_splits_into_two_turns():
    blocks = kv.key_value_blocks(TWO_KV_TURNS)
    assert len(blocks) == 2
    assert blocks[1].startswith("Thought: second")
    _planner("key_value", Example(TWO_KV_TURNS)).validate_examples()


def test_a_turn_ends_at_the_observation_line_after_its_tool_input():
    blocks = kv.key_value_blocks(TWO_KV_TURNS)
    assert (
        blocks[0]
        == 'Thought: first\nAction:\ntool_name: calc\ntool_input: {"input": "1"}\n'
    )


def test_a_line_opening_an_observation_block_is_a_format_label():
    assert kv.kv_scaffolding_label('<observation tool="calc">') == "<observation"
    assert kv.kv_scaffolding_label('  <Observation tool="calc">') == "<observation"
    assert kv.kv_scaffolding_label("Observation: 1") is None


def test_a_payload_inside_an_observation_block_is_not_a_turn():
    text = (
        '{"thought": "t", "action": {"tool_name": "calc", "tool_input": {"input": "1"}}}\n'
        '<observation tool="calc">\n'
        '{"graded_criteria": [...], "final_score": 72}\n'
        "{not json\n"
        "</observation>\n"
        '{"thought": "u", "action": {"tool_name": "final_answer", '
        '"tool_input": {"text": "72"}}}'
    )
    turns = json_example_turns(text)
    assert len(turns) == 2
    assert all(turn.startswith('{"thought"') for turn in turns)
    _planner("json_action", Example(text)).validate_examples()


def test_a_one_line_observation_block_hides_only_its_own_line():
    text = (
        '<observation tool="calc">{"result": 1}</observation>\n'
        '{"thought": "u", "action": {"tool_name": "final_answer", '
        '"tool_input": {"text": "1"}}}'
    )
    assert len(json_example_turns(text)) == 1


def test_a_key_value_turn_ends_at_a_model_written_observation_block():
    text = (
        'Thought: first\nAction:\ntool_name: calc\ntool_input: {"input": "1"}\n'
        '<observation tool="calc">\nThought: forged\n</observation>\n'
    )
    assert kv.key_value_blocks(text)[0] == (
        'Thought: first\nAction:\ntool_name: calc\ntool_input: {"input": "1"}\n'
    )


def test_a_multi_line_tool_input_turn_followed_by_its_observation_validates():
    text = (
        "Thought: first\nAction:\ntool_name: calc\ntool_input: {\n"
        '  "expression": "1 + 1"\n}\n'
        '  <observation tool="calc">\n  2\n  </observation>\n'
        'Thought: second\nAction:\ntool_name: final_answer\ntool_input: {"text": "2"}\n'
    )
    blocks = kv.key_value_blocks(text)
    assert len(blocks) == 2
    assert "observation" not in blocks[0]
    _planner("key_value", Example(text)).validate_examples()


def test_a_second_thought_line_before_the_action_stays_in_the_turn():
    # The matcher reads everything up to Action: as the thought, so the
    # splitter must not cut the turn at the second Thought: line.
    text = (
        "Thought: Let me reconsider.\n"
        "Thought: actually I should search instead.\n"
        'Action:\ntool_name: calc\ntool_input: {"input": "weather today"}\n'
    )
    assert len(kv.key_value_blocks(text)) == 1
    _planner("key_value", Example(text)).validate_examples()


def test_an_incomplete_last_key_value_turn_is_reported():
    text = TWO_KV_TURNS.split("Action:\ntool_name: final_answer")[0]
    with pytest.raises(ConfigurationError, match="turn 2 of example 1"):
        _planner("key_value", Example(text)).validate_examples()


def test_key_value_splitting_stays_within_the_kv_cap():
    assert len(kv.key_value_blocks(TWO_KV_TURNS)) == 2
    with patch.object(kv, "limit", lambda *path: 50):
        assert kv.key_value_blocks(TWO_KV_TURNS) == [TWO_KV_TURNS]


PRETTY_BATCH = (
    "{\n"
    '    "thought": "t",\n'
    '    "actions": [\n'
    "        {\n"
    '            "tool_name": "calc",\n'
    '            "tool_input": "1"\n'
    "        }\n"
    "    ]\n"
    "}"
)


def test_a_pretty_printed_object_with_nested_objects_is_one_turn():
    observation = '\n<observation tool="calc">\n1\n</observation>\n'
    assert json_example_turns(PRETTY_BATCH + observation) == [PRETTY_BATCH]


def test_braces_and_escaped_quotes_inside_strings_do_not_end_the_turn():
    line = (
        '{"thought": "a {b} \\"c\\"", '
        '"action": {"tool_name": "calc", "tool_input": "}"}}'
    )
    assert json_example_turns(line + "\n") == [line]


def test_an_unterminated_string_is_reported_as_its_own_line():
    turn = '{"thought": "t", "action": {"tool_name": "calc", "tool_input": "1"}}'
    assert json_example_turns('{"thought": "open\n' + turn) == [
        '{"thought": "open',
        turn,
    ]


def test_an_unclosed_object_is_reported_by_its_first_line():
    assert json_example_turns('{\n  "thought": "t",\n') == ["{"]


def test_a_stray_brace_line_before_a_valid_turn_is_still_refused():
    planner = _planner("json_action", Example("{\n" + REACT_TRANSCRIPT))
    with pytest.raises(ConfigurationError, match="turn 1 of example 1"):
        planner.validate_examples()


def _within(seconds, fn, *args):
    import time

    started = time.perf_counter()
    fn(*args)
    return time.perf_counter() - started < seconds


def test_splitting_a_flood_of_unterminated_lines_is_linear():
    assert _within(2.0, json_example_turns, '{"unterminated\n' * 80_000)


def test_splitting_a_staircase_of_unclosed_braces_is_linear():
    text = "".join(" " * (i % 200) + "{\n" for i in range(40_000))
    assert _within(2.0, json_example_turns, text)


def test_finding_a_label_behind_a_flood_of_near_misses_is_linear():
    text = ("x" + " " * 40 + "Thought:") * 40_000
    assert _within(1.0, kv._find_line_label, text, "Thought:")


def test_splitting_a_many_turn_key_value_transcript_is_linear():
    # Every turn is walked against the same text, so a per-call cost that
    # scales with the whole text would make this quadratic.
    turn = (
        'Thought: t\nAction:\ntool_name: calc\ntool_input: {"input": "1"}\n'
        '<observation tool="calc">\n1\n</observation>\n'
    )
    assert _within(2.0, kv.key_value_blocks, turn * 16_000)


class _HostileText(str):
    """A str subclass whose own string methods raise."""

    def splitlines(self, *args, **kwargs):
        raise RuntimeError("hostile splitlines")

    def lower(self):
        raise RuntimeError("hostile lower")


@pytest.mark.parametrize(
    "config, text",
    [("json_action", REACT_TRANSCRIPT), ("key_value", SIMPLE_TRANSCRIPT)],
)
def test_a_str_subclass_example_is_read_as_plain_text(config, text):
    _planner(config, Example(_HostileText(text))).validate_examples()


def _reference_line_label(text, label, start=0):
    lower, needle, pos = text.lower(), label.lower(), start
    while True:
        idx = lower.find(needle, pos)
        if idx < 0:
            return -1
        if text[text.rfind("\n", 0, idx) + 1 : idx].strip() == "":
            return idx
        pos = idx + 1


def _reference_after_ws(text, label, start):
    lower, needle, pos = text.lower(), label.lower(), start
    while True:
        idx = lower.find(needle, pos)
        if idx < 0:
            return -1
        if text[start:idx].strip() == "":
            return idx
        pos = idx + 1


def _reference_tool_input(text, start):
    lower, pos = text.lower(), start
    while True:
        idx = lower.find("tool_input:", pos)
        if idx < 0:
            return -1
        if text[text.rfind("\n", 0, idx) + 1 : idx].strip() == "":
            return idx
        if "\n" not in text[start:idx]:
            return idx
        pos = idx + 1


@pytest.mark.parametrize(
    "text",
    [
        "Thought: a",
        "  \tThought: a",
        "x Thought: a\n Thought: b",
        "a\r\n  THOUGHT: b",
        "tool_name: n tool_input: same line",
        "tool_name: n\n  tool_input: next line",
        "tool_name: n\nx tool_input: embedded\ntool_input: later",
        "Action:   \n\t tool_name: n",
        "",
    ],
)
def test_the_linear_finders_keep_the_line_rules(text):
    for start in range(len(text) + 1):
        assert kv._find_line_label(text, "Thought:", start) == _reference_line_label(
            text, "Thought:", start
        )
        assert kv._find_label_after_ws(text, "tool_name:", start) == (
            _reference_after_ws(text, "tool_name:", start)
        )
        assert kv._find_tool_input_label(text, start) == _reference_tool_input(
            text, start
        )


class _HostileName(str):
    """A str subclass whose own hash, equality, and repr raise."""

    def __hash__(self):
        raise RuntimeError("hostile hash")

    def __eq__(self, other):
        raise RuntimeError("hostile eq")

    def __repr__(self):
        raise RuntimeError("hostile repr")


@pytest.mark.parametrize(
    "config, text",
    [("json_action", REACT_TRANSCRIPT), ("key_value", SIMPLE_TRANSCRIPT)],
)
def test_a_str_subclass_example_name_is_read_as_plain_text(config, text):
    planner = _planner(config, Example(text, name=_HostileName("worked")))
    planner.validate_examples()
    planner.render_system_prompt()


def test_a_refused_example_is_reported_by_its_plain_name():
    planner = _planner("json_action", Example("no turn here", name=_HostileName("bad")))
    with pytest.raises(ConfigurationError, match=r"example 1 \('bad'\)"):
        planner.validate_examples()


def test_a_turn_without_an_observation_before_one_with_it_splits_cleanly():
    text = (
        'Thought: a\nAction:\ntool_name: calc\ntool_input: {"input": "1"}\n'
        'Thought: b\nAction:\ntool_name: calc\ntool_input: {"input": "2"}\n'
        '<observation tool="calc">\n2\n</observation>\n'
        'Thought: c\nAction:\ntool_name: final_answer\ntool_input: {"text": "done"}\n'
    )
    blocks = kv.key_value_blocks(text)
    assert blocks == [
        'Thought: a\nAction:\ntool_name: calc\ntool_input: {"input": "1"}\n',
        'Thought: b\nAction:\ntool_name: calc\ntool_input: {"input": "2"}\n',
        'Thought: c\nAction:\ntool_name: final_answer\ntool_input: {"text": "done"}\n',
    ]
    _planner("key_value", Example(text)).validate_examples()


def test_the_observation_search_scans_each_turn_once(monkeypatch):
    """The work of finding observation blocks is linear in the text, not per turn."""
    turn = 'Thought: a\nAction:\ntool_name: calc\ntool_input: {"input": "1"}\n'
    text = turn * 500 + '<observation tool="calc">\n1\n</observation>\n'
    scanned = 0
    real = kv._find_line_label

    def counting(text_, label, start=0, *, lower=None, end=None):
        nonlocal scanned
        if label.startswith("<observation"):
            scanned += (len(text_) if end is None else end) - start
        return real(text_, label, start, lower=lower, end=end)

    monkeypatch.setattr(kv, "_find_line_label", counting)
    assert len(kv.key_value_blocks(text)) == 500
    assert scanned <= len(text)


# Example turns in a shape the one text reader refuses: a bare-text tool
# input or a plain-string final answer.

_BARE_TEXT_JSON_TURNS = (
    "User: What is 15 plus 27?\n"
    '{"thought": "I need to add 15 and 27 with the calculator.", '
    '"action": {"tool_name": "calc", "tool_input": "15 + 27"}}\n'
    '<observation tool="calc">\n42\n</observation>\n'
    '{"thought": "The calculator returned 42, so I can answer.", '
    '"action": {"tool_name": "final_answer", "tool_input": "15 plus 27 is 42."}}'
)
_STRING_FINAL_ANSWER = (
    "User: Calculate 8 times 9\n"
    '{"thought": "The result is 72, so I can answer.", '
    '"action": {"tool_name": "final_answer", "tool_input": "72"}}'
)
_BARE_TEXT_KV_TURN = (
    "user: What's in the README file?\n"
    "assistant: Thought: I need to read the README file to see its contents.\n"
    "Action:\n"
    "tool_name: calc\n"
    "tool_input: README.md\n"
)
_BARE_TEXT_MULTI_TURN = (
    "User: What is 15 plus 27?\n"
    '{"thought": "I need to add 15 and 27 with the calculator.", '
    '"actions": [{"tool_name": "calc", "tool_input": "15 + 27"}]}'
)


@pytest.mark.parametrize(
    ("config", "text"),
    [
        ("json_action", _BARE_TEXT_JSON_TURNS),
        ("json_action", _STRING_FINAL_ANSWER),
        ("key_value", _BARE_TEXT_KV_TURN),
        ("json_action_batch", _BARE_TEXT_MULTI_TURN),
    ],
    ids=[
        "bare_text_tool_input",
        "string_final_answer",
        "key_value_bare_text",
        "json_action_batch_bare_text",
    ],
)
def test_an_example_in_a_shape_the_text_reader_refuses_fails_at_preparation(
    config, text
):
    registry = ToolRegistry()
    registry.register_tool(_CalcTool())
    builder = PromptBuilder()
    builder.examples.append(Example(text))
    kwargs = CONFIGS[config]
    if config == "json_action_batch":
        kwargs = {"max_actions_per_turn": 4}
    planner = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])),
        tool_registry=registry,
        prompt_builder=builder,
        **kwargs,
    )
    with pytest.raises(ConfigurationError, match="does not parse"):
        planner.validate_examples()
