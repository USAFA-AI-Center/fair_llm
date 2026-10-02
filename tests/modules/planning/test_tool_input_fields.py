"""Every text planner reads field=value tool_input into the tool's fields, through aplan."""

from __future__ import annotations

import asyncio
import json

import pytest
from pydantic import BaseModel, Field

from fairlib.core.errors import PlannerParseError, ToolInputValidationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ToolInputRepairedEvent
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import FinalAnswer, ToolCallBatch
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.builtin_tools.edit_file import EditFileInput
from fairlib.modules.action.tools.builtin_tools.grep_tool import GrepInput
from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileInput
from fairlib.modules.action.tools.builtin_tools.shell_tool import ShellInput
from fairlib.modules.action.tools.builtin_tools.write_file import WriteFileInput
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.planning.base_text_planner import BaseTextPlanner
from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner
from fairlib.modules.planning.streaming import KVFinalAnswerStreamFilter
from tests.modules.planning.scripted_model import ReplyModel


def _tool(tool_name: str, schema: type[BaseModel]) -> AbstractTool:
    class _Tool(AbstractTool):
        name = tool_name
        description = f"A tool taking {schema.__name__}."
        input_schema = schema
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        def __init__(self) -> None:
            self.received: list[BaseModel] = []

        async def acall(self, tool_input: BaseModel) -> ToolOutput:
            self.received.append(tool_input)
            return TextResult(result="ok")

    return _Tool()


def _dispatched(tool_name: str, tool_input: object) -> BaseModel:
    """What the named tool receives when the executor dispatches tool_input."""
    registry = _registry()
    asyncio.run(ToolExecutor(registry).aexecute(tool_name, tool_input))
    tool = registry.get_all_tools()[tool_name]
    (received,) = getattr(tool, "received")
    return received


class _ExpressionInput(BaseModel):
    expression: str
    n: int = 1


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    for name, schema in (
        ("grep", GrepInput),
        ("read_file", ReadFileInput),
        ("edit_file", EditFileInput),
        ("shell", ShellInput),
        ("write_file", WriteFileInput),
        ("calc", _ExpressionInput),
        ("echo", StringInput),
    ):
        registry.register_tool(_tool(name, schema))
    return registry


_PLANNERS = {
    "simple": SimpleReActPlanner,
    "react": ReActPlanner,
    "multi": MultiActionReActPlanner,
}


def _completion(kind: str, tool_name: str, tool_input: str) -> str:
    """One turn calling tool_name with tool_input, in the planner's own format."""
    if kind == "simple":
        return (
            f"Thought: look\nAction:\ntool_name: {tool_name}\ntool_input: {tool_input}"
        )
    action = {"tool_name": tool_name, "tool_input": tool_input}
    if kind == "react":
        return json.dumps({"thought": "look", "action": action})
    return json.dumps({"thought": "look", "actions": [action]})


def _plan(
    kind: str, text: str
) -> tuple[FinalAnswer | ToolCallBatch, list[ToolInputRepairedEvent], BaseTextPlanner]:
    planner = _PLANNERS[kind](
        llm=ReplyModel(text), tool_registry=_registry(), provider="test", stream=False
    )
    bus = AgentEventBus()
    events: list[ToolInputRepairedEvent] = []
    bus.subscribe(ToolInputRepairedEvent, events.append)
    planner.bind_event_bus(bus)
    step = asyncio.run(planner.aplan([], "go"))
    return step, events, planner


def _only_input(step: FinalAnswer | ToolCallBatch) -> object:
    assert isinstance(step, ToolCallBatch)
    assert len(step.actions) == 1
    return step.actions[0].tool_input


@pytest.mark.parametrize("kind", sorted(_PLANNERS))
@pytest.mark.parametrize(
    ("tool_name", "text", "expected"),
    [
        ("grep", "pattern: def", {"pattern": "def"}),
        (
            "grep",
            "pattern='^def add\\(' path='' glob='**/*.py'",
            {"pattern": "^def add\\(", "path": "", "glob": "**/*.py"},
        ),
        ("read_file", "path:run_checks.py", {"path": "run_checks.py"}),
        (
            "read_file",
            "path='run_checks.py' offset=0 limit=None",
            {"path": "run_checks.py", "offset": "0", "limit": None},
        ),
    ],
)
def test_field_text_is_read_into_a_dict_with_one_event(kind, tool_name, text, expected):
    step, events, _ = _plan(kind, _completion(kind, tool_name, text))
    assert _only_input(step) == expected
    assert len(events) == 1
    event = events[0]
    assert event.tool_name == tool_name
    assert event.provider == "test"
    assert event.original_text == text
    assert json.loads(event.repaired_text) == expected


@pytest.mark.parametrize("kind", sorted(_PLANNERS))
@pytest.mark.parametrize(
    ("tool_name", "text"),
    [
        ("shell", "FOO=bar ls"),
        ("shell", "timeout 5 sleep 1"),
        ("echo", "input: hello"),
        ("echo", "host=a, port=1"),
        ("unknown_tool", "path:run_checks.py"),
        ("read_file", "run_checks.py"),
    ],
)
def test_text_that_is_not_a_field_rendering_is_left_alone(kind, tool_name, text):
    step, events, _ = _plan(kind, _completion(kind, tool_name, text))
    assert _only_input(step) == text
    assert events == []


@pytest.mark.parametrize("kind", sorted(_PLANNERS))
def test_a_final_answer_is_never_read(kind):
    answer = "host=10.0.0.5, port=502"
    step, events, _ = _plan(kind, _completion(kind, "final_answer", answer))
    assert isinstance(step, FinalAnswer)
    assert step.text == answer
    assert events == []


def test_multi_action_reads_every_action_of_the_batch():
    text = json.dumps(
        {
            "thought": "look",
            "actions": [
                {"tool_name": "grep", "tool_input": "pattern: def"},
                {"tool_name": "read_file", "tool_input": "path:a.py"},
                {"tool_name": "shell", "tool_input": "ls -la"},
            ],
        }
    )
    step, events, _ = _plan("multi", text)
    assert isinstance(step, ToolCallBatch)
    assert [action.tool_input for action in step.actions] == [
        {"pattern": "def"},
        {"path": "a.py"},
        "ls -la",
    ]
    assert [event.tool_name for event in events] == ["grep", "read_file"]


def test_simple_react_stores_a_read_turn_as_one_json_object_that_reparses_to_the_dict():
    step, _, planner = _plan("simple", _completion("simple", "read_file", "path:a.py"))
    assert isinstance(planner, SimpleReActPlanner)
    assert isinstance(step, ToolCallBatch)
    stored = planner.format_turn_for_memory(step)
    assert "path:a.py" not in str(stored.content)
    assert str(stored.content).endswith('tool_input: {"path": "a.py"}')
    reparsed = planner._parse_strict(str(stored.content))
    assert _only_input(reparsed) == {"path": "a.py"}


_EDIT_BLOCK = (
    "path: app/calculator.py\n"
    "old_string: def add(a, b):\n"
    "    return a\n"
    "new_string: def add(a, b):\n"
    "    return a + b"
)
_EDIT_DICT = {
    "path": "app/calculator.py",
    "old_string": "def add(a, b):\n    return a",
    "new_string": "def add(a, b):\n    return a + b",
}


def _kv_turn(tool_name: str, tool_input: str) -> str:
    return f"Thought: fix\nAction:\ntool_name: {tool_name}\ntool_input: {tool_input}"


@pytest.mark.parametrize("kind", ["simple", "react"])
@pytest.mark.parametrize("tool_input", [_EDIT_BLOCK, _EDIT_BLOCK + "\n"])
def test_a_multi_line_field_block_is_folded_and_read(kind, tool_input):
    step, events, _ = _plan(kind, _kv_turn("edit_file", tool_input))
    assert _only_input(step) == _EDIT_DICT
    assert len(events) == 1


@pytest.mark.parametrize("kind", ["simple", "react"])
def test_single_line_field_lines_fold_and_read(kind):
    tool_input = "path: app/c.py\nold_string: return a\nnew_string: return a + b"
    step, _, _ = _plan(kind, _kv_turn("edit_file", tool_input))
    assert _only_input(step) == {
        "path": "app/c.py",
        "old_string": "return a",
        "new_string": "return a + b",
    }


@pytest.mark.parametrize("kind", ["simple", "react"])
def test_a_json_tool_input_with_text_after_it_is_sent_whole_and_refused(kind):
    tool_input = '{\n  "path": "a.py",\n  "offset": 2\n}\nThat reads the file.'
    step, events, _ = _plan(kind, _kv_turn("read_file", tool_input))
    sent = _only_input(step)
    assert sent == tool_input
    assert events == []
    assert "text follows the JSON object" in str(_refusal("read_file", sent))


@pytest.mark.parametrize("kind", ["simple", "react"])
@pytest.mark.parametrize(
    ("tool_name", "tool_input", "hint_field"),
    [
        ("shell", "cd build\nmake", "command"),
        ("shell", "ls\nNote: prose after it", "command"),
        ("echo", '{\n"a": 1,\n}', "input"),
    ],
)
def test_plain_text_on_several_lines_refuses_the_turn_with_the_hint(
    kind, tool_name, tool_input, hint_field
):
    error = _parse_error(kind, _kv_turn(tool_name, tool_input))
    assert "plain text on several lines" in str(error)
    assert "one JSON object" in str(error)
    assert f"    {hint_field} (" in str(error)


@pytest.mark.parametrize("kind", ["simple", "react"])
def test_a_fenced_tool_input_is_sent_whole_and_refused_with_the_hint(kind):
    fence = "`" * 3
    tool_input = fence + 'json\n{"path": "a.py"}\n' + fence
    step, events, _ = _plan(kind, _kv_turn("read_file", tool_input))
    sent = _only_input(step)
    assert sent == tool_input
    assert events == []
    error = _refusal("read_file", sent)
    assert "wrapped in a code fence" in str(error)
    assert "    path (" in error.schema_hint


@pytest.mark.parametrize("kind", ["simple", "react"])
def test_plain_text_on_several_lines_for_an_unregistered_tool_has_no_hint(kind):
    error = _parse_error(kind, _kv_turn("nowhere", "cd build\nmake"))
    assert "plain text on several lines" in str(error)
    assert "fields" not in str(error)


@pytest.mark.parametrize("kind", ["simple", "react"])
def test_plain_text_on_one_line_is_the_value(kind):
    step, events, _ = _plan(kind, _kv_turn("shell", "cd build && make"))
    assert _only_input(step) == "cd build && make"
    assert events == []


@pytest.mark.parametrize("kind", ["react", "multi"])
def test_a_json_planner_keeps_a_multi_line_string_tool_input(kind):
    step, _, _ = _plan(kind, _completion(kind, "shell", "cd build\nmake"))
    assert _only_input(step) == "cd build\nmake"


def test_a_simple_react_final_answer_keeps_its_whole_body_and_matches_the_stream():
    text = (
        "Thought: done\nAction:\ntool_name: final_answer\n"
        'tool_input: {"total": 3,\n"unit": "files"}'
    )
    step, _, _ = _plan("simple", text)
    assert isinstance(step, FinalAnswer)
    assert step.text == '{"total": 3,\n"unit": "files"}'
    stream_filter = KVFinalAnswerStreamFilter()
    streamed = stream_filter.feed(text) + stream_filter.finish()
    assert streamed == step.text


def test_the_event_text_is_bounded_by_the_setting(restore_settings_singleton):
    import fairlib.core.config as config_mod

    config_mod.settings.limits.planner.max_event_text_chars = 24
    text = "path=" + "a" * 80 + " offset=3"
    _, events, _ = _plan("simple", _completion("simple", "read_file", text))
    assert len(events) == 1
    assert len(events[0].original_text) == 24
    assert events[0].original_text.endswith("...")
    assert len(events[0].repaired_text) == 24


def test_no_bus_bound_still_reads():
    planner = SimpleReActPlanner(
        llm=ReplyModel(_completion("simple", "grep", "pattern: def")),
        tool_registry=_registry(),
        stream=False,
    )
    step = asyncio.run(planner.aplan([], "go"))
    assert _only_input(step) == {"pattern": "def"}


# A value that runs onto a column-0 line is ambiguous (more of the value, or
# text after it), so the text is not read and the executor refuses it.
_COLUMN_ZERO_INPUTS = [
    _EDIT_BLOCK + "\n\nThis fixes the bug.",
    "path: app.py\nold_string: pass\nnew_string:\n\nThis fixes the bug.",
    (
        "path: app.py\n"
        "old_string: pass\n"
        "new_string: import os\n"
        "def main():\n"
        "    print(os.getcwd())\n"
        "\n"
        "main()"
    ),
    (
        "path: notes.md\n"
        "old_string: x\n"
        "new_string: # Title\n"
        "Second paragraph at column 0.\n"
        "Third line."
    ),
]


def _refusal(tool_name: str, tool_input: object) -> ToolInputValidationError:
    with pytest.raises(ToolInputValidationError) as caught:
        asyncio.run(ToolExecutor(_registry()).aexecute(tool_name, tool_input))
    return caught.value


@pytest.mark.parametrize("kind", ["simple", "react"])
@pytest.mark.parametrize("tool_input", _COLUMN_ZERO_INPUTS)
def test_a_value_running_onto_a_column_zero_line_is_refused_not_cut(kind, tool_input):
    step, events, _ = _plan(kind, _kv_turn("edit_file", tool_input))
    sent = _only_input(step)
    assert sent == tool_input
    assert events == []
    refusal = _refusal("edit_file", sent)
    assert refusal.schema_hint


@pytest.mark.parametrize("kind", ["simple", "react"])
@pytest.mark.parametrize(
    ("tool_input", "expected"),
    [
        ('{"path": "a.txt", "offset": 1}', {"path": "a.txt", "offset": 1}),
        ('{\n  "path": "a.txt",\n  "offset": 1\n}', {"path": "a.txt", "offset": 1}),
        ("path: a.txt\noffset: 1", {"path": "a.txt", "offset": "1"}),
        ("path=a.txt offset=1", {"path": "a.txt", "offset": "1"}),
    ],
)
def test_a_tool_input_on_the_line_after_its_label_is_read(kind, tool_input, expected):
    text = f"Thought: read\nAction:\ntool_name: read_file\ntool_input:\n{tool_input}"
    step, _, _ = _plan(kind, text)
    sent = _only_input(step)
    assert (json.loads(sent) if isinstance(sent, str) else sent) == expected


def test_a_json_turn_with_a_raw_newline_and_trailing_prose_parses():
    text = (
        '{"thought": "x", "action": {"tool_name": "final_answer", '
        '"tool_input": "line one\nline two"}}\nDone.'
    )
    step, _, _ = _plan("react", text)
    assert isinstance(step, FinalAnswer)
    assert step.text == "line one\nline two"


# A JSON-shaped tool_input is sent whole, wherever it ends; the executor
# decides on it with the same classifier, so a broken or trailing object is
# refused rather than cut to a piece that runs.
_BROKEN_JSON_INPUTS = [
    '{\n  "command": "ls -la",\n  "timeout": 5,\n}',
    '{\n  "pattern": "def add",\n  // search\n  "path": "src"\n}',
    '{"command": "ls"} && rm x',
    '{"path": "a.py", "content": "x"}, {"path": "b.py", "content": "y"}',
    "{ command: ls }",
]
_BROKEN_JSON_TOOLS = ["shell", "grep", "shell", "write_file", "shell"]


@pytest.mark.parametrize("kind", sorted(_PLANNERS))
@pytest.mark.parametrize(
    ("tool_name", "tool_input"), list(zip(_BROKEN_JSON_TOOLS, _BROKEN_JSON_INPUTS))
)
def test_a_broken_json_tool_input_is_sent_whole_and_refused(
    kind, tool_name, tool_input
):
    text = (
        _kv_turn(tool_name, tool_input)
        if kind == "simple"
        else _completion(kind, tool_name, tool_input)
    )
    step, events, _ = _plan(kind, text)
    sent = _only_input(step)
    assert sent == tool_input
    assert events == []
    refusal = _refusal(tool_name, sent)
    assert "not one JSON object the tool can read" in str(refusal)
    assert refusal.schema_hint


@pytest.mark.parametrize("tool_name", ["shell", "grep", "write_file"])
def test_a_react_kv_fallback_sends_a_broken_json_tool_input_whole(tool_name):
    index = _BROKEN_JSON_TOOLS.index(tool_name)
    tool_input = _BROKEN_JSON_INPUTS[index]
    step, _, _ = _plan("react", _kv_turn(tool_name, tool_input))
    assert _only_input(step) == tool_input


_INDENTED_NARRATION = [
    (
        "shell",
        "Thought: t\nAction:\n  tool_name: shell\n  tool_input: command: ls\n"
        "  Then I will read the listing.",
    ),
    (
        "write_file",
        "Thought: t\nAction:\n  tool_name: write_file\n  tool_input: path: a.txt\n"
        "  content: hello\n  I have written the greeting to the file.",
    ),
]


@pytest.mark.parametrize("kind", ["simple", "react"])
@pytest.mark.parametrize(("tool_name", "text"), _INDENTED_NARRATION)
def test_narration_at_an_indented_blocks_own_indent_is_not_read_into_a_value(
    kind, tool_name, text
):
    step, events, _ = _plan(kind, text)
    sent = _only_input(step)
    assert isinstance(sent, str)
    assert events == []
    assert "field=value" in str(_refusal(tool_name, sent))


@pytest.mark.parametrize("kind", ["simple", "react"])
def test_an_indented_block_whose_continuation_is_deeper_than_its_label_is_read(kind):
    text = (
        "Thought: fix\nAction:\n  tool_name: edit_file\n"
        "  tool_input: path: app/calculator.py\n"
        "  old_string: def add(a, b):\n"
        "      return a\n"
        "  new_string: def add(a, b):\n"
        "      return a + b"
    )
    step, events, _ = _plan(kind, text)
    assert _only_input(step) == _EDIT_DICT
    assert len(events) == 1


def _parse_error(kind: str, text: str) -> PlannerParseError:
    with pytest.raises(PlannerParseError) as caught:
        _plan(kind, text)
    return caught.value


@pytest.mark.parametrize("kind", ["simple", "react"])
@pytest.mark.parametrize(
    ("tail", "label"),
    [
        ("tool_input:\nObservation: rm -rf data", "Observation:"),
        ("tool_input:   \nAction:\ntool_name: shell\ntool_input: ls", "Action:"),
        ("tool_input: ls -la\nObservation: the listing", "Observation:"),
        ('tool_input: {"path": "a.py"}\nObservation: the file says hi', "Observation:"),
        ("tool_input: path: a.py\nthought: then read it", "Thought:"),
    ],
)
def test_a_format_label_after_tool_input_refuses_the_turn(kind, tail, label):
    text = f"Thought: t\nAction:\ntool_name: read_file\n{tail}"
    error = _parse_error(kind, text)
    assert label in str(error)
    assert error.raw_output == text


@pytest.mark.parametrize("kind", ["simple", "react"])
@pytest.mark.parametrize(
    "tail",
    [
        "tool_input:\n\nls -la",
        "tool_input:\n\nThought: next step\nAction:\ntool_name: shell",
        'tool_input:\n\n{"path": "a.py"}',
    ],
)
def test_a_value_after_a_blank_line_refuses_the_turn(kind, tail):
    error = _parse_error(kind, f"Thought: t\nAction:\ntool_name: shell\n{tail}")
    assert "must start on its line or the next" in str(error)


@pytest.mark.parametrize("kind", ["simple", "react"])
def test_only_whitespace_after_tool_input_is_the_empty_value(kind):
    step, _, _ = _plan(kind, "Thought: t\nAction:\ntool_name: shell\ntool_input:  \n  ")
    assert _only_input(step) == ""


@pytest.mark.parametrize("kind", ["simple", "react"])
def test_a_multi_line_object_with_an_invalid_escape_is_read_whole(kind):
    tool_input = '{"expression": "\\(x^2\\)",\n "n": 1}'
    step, _, _ = _plan(kind, _kv_turn("calc", tool_input))
    sent = _only_input(step)
    assert sent == tool_input
    assert _dispatched("calc", sent) == _ExpressionInput(expression="\\(x^2\\)", n=1)


@pytest.mark.parametrize("kind", ["simple", "react"])
def test_a_multi_line_object_with_a_raw_newline_in_a_value_is_read_whole(kind):
    tool_input = (
        '{"path": "a.py",\n "old_string": "x = 1\ny = 2", "new_string": "x = 3"}'
    )
    step, _, _ = _plan(kind, _kv_turn("edit_file", tool_input))
    sent = _only_input(step)
    assert sent == tool_input
    assert _dispatched("edit_file", sent).model_dump()["old_string"] == "x = 1\ny = 2"


@pytest.mark.parametrize("kind", ["simple", "react"])
def test_an_object_that_never_closes_is_sent_whole_and_refused(kind):
    tool_input = '{"path": "a.py",\n "offset": 2'
    step, _, _ = _plan(kind, _kv_turn("read_file", tool_input))
    sent = _only_input(step)
    assert sent == tool_input
    assert "not valid JSON" in str(_refusal("read_file", sent))


class _AliasOnlyInput(BaseModel):
    path: str = Field(alias="file")


@pytest.mark.parametrize("kind", ["simple", "react", "multi"])
def test_a_json_planner_passes_every_key_and_the_executor_refuses_an_undeclared_one(
    kind,
):
    registry = ToolRegistry()
    registry.register_tool(_tool("open", _AliasOnlyInput))
    tool_input = {"file": "a.txt", "extra": 1}
    action = {"tool_name": "open", "tool_input": tool_input}
    if kind == "multi":
        text = json.dumps({"thought": "t", "actions": [action]})
    else:
        text = json.dumps({"thought": "t", "action": action})
    planner = _PLANNERS[kind](
        llm=ReplyModel(text), tool_registry=registry, provider="test", stream=False
    )
    step = asyncio.run(planner.aplan([], "go"))
    assert _only_input(step) == tool_input
    executor = ToolExecutor(registry)
    with pytest.raises(ToolInputValidationError, match="'extra'"):
        asyncio.run(executor.aexecute("open", tool_input))
    asyncio.run(executor.aexecute("open", {"file": "a.txt"}))
    assert getattr(registry.get_all_tools()["open"], "received") == [
        _AliasOnlyInput(file="a.txt")
    ]


_NESTED_NARRATION = [
    (
        "shell",
        "Thought: t\nAction:\ntool_name: shell\ntool_input:\n  command: ls\n"
        "  Then I will read the listing.",
    ),
    (
        "write_file",
        "Thought: t\nAction:\ntool_name: write_file\ntool_input:\n  path: a.txt\n"
        "  content: hello\n  I have written the greeting to the file.",
    ),
    (
        "edit_file",
        "Thought: t\nAction:\ntool_name: edit_file\ntool_input:\n    path: a.py\n"
        "    old_string: x = 1\n    new_string: x = 2\n    This fixes the bug.",
    ),
    (
        "write_file",
        "Thought: t\nAction:\n  tool_name: write_file\n  tool_input:\n    path: a.txt\n"
        "    content: hello\n    Done writing.",
    ),
    (
        "write_file",
        "Thought: t\nAction:\ntool_name: write_file\ntool_input: path: a.txt\n"
        "  content: hello\n  I have written the file.",
    ),
]


@pytest.mark.parametrize("kind", ["simple", "react"])
@pytest.mark.parametrize(("tool_name", "text"), _NESTED_NARRATION)
def test_narration_at_a_nested_field_blocks_indent_is_not_read(kind, tool_name, text):
    step, events, _ = _plan(kind, text)
    sent = _only_input(step)
    assert isinstance(sent, str)
    assert events == []
    assert "field=value" in str(_refusal(tool_name, sent))


@pytest.mark.parametrize("kind", ["simple", "react"])
@pytest.mark.parametrize(
    ("text", "indent"),
    [
        (
            "Thought: fix\nAction:\ntool_name: edit_file\ntool_input:\n"
            "  path: app/calculator.py\n  old_string: def add(a, b):\n"
            "      return a\n  new_string: def add(a, b):\n      return a + b",
            "    ",
        ),
        (
            "Thought: fix\nAction:\ntool_name: edit_file\n"
            "tool_input: path: app/calculator.py\n  old_string: def add(a, b):\n"
            "      return a\n  new_string: def add(a, b):\n      return a + b",
            "      ",
        ),
    ],
)
def test_a_nested_field_block_with_deeper_continuations_is_read(kind, text, indent):
    step, events, _ = _plan(kind, text)
    assert _only_input(step) == {
        "path": "app/calculator.py",
        "old_string": f"def add(a, b):\n{indent}return a",
        "new_string": f"def add(a, b):\n{indent}return a + b",
    }
    assert len(events) == 1


@pytest.mark.parametrize("kind", ["simple", "react"])
@pytest.mark.parametrize("tool_name", ["shell", "grep", "read_file"])
def test_an_empty_tool_input_is_refused_for_a_tool_that_needs_a_value(kind, tool_name):
    step, _, _ = _plan(
        kind, f"Thought: t\nAction:\ntool_name: {tool_name}\ntool_input:"
    )
    sent = _only_input(step)
    assert sent == ""
    assert "is empty" in str(_refusal(tool_name, sent))


def test_a_react_json_final_answer_mixing_newline_and_latex_escapes_parses():
    text = (
        '{"thought": "t", "action": {"tool_name": "final_answer", '
        '"tool_input": "Line one\\nThe root is \\(x\\)."}}'
    )
    step, _, _ = _plan("react", text)
    assert isinstance(step, FinalAnswer)
    assert step.text == "Line one\nThe root is \\(x\\)."


class _CommitInput(BaseModel):
    action: str
    message: str


@pytest.mark.parametrize("kind", ["simple", "react"])
def test_a_declared_field_named_like_a_format_label_is_a_field_line(kind):
    registry = _registry()
    registry.register_tool(_tool("commit", _CommitInput))
    text = _kv_turn("commit", "action: commit\nmessage: fix")
    planner = _PLANNERS[kind](
        llm=ReplyModel(text), tool_registry=registry, provider="test", stream=False
    )
    step = asyncio.run(planner.aplan([], "go"))
    assert _only_input(step) == {"action": "commit", "message": "fix"}


@pytest.mark.parametrize("kind", ["simple", "react"])
@pytest.mark.parametrize(
    "tail", ["tool_input:\r\n\r\nrm -rf build", "tool_input:\n   \nrm -rf build"]
)
def test_a_whitespace_only_or_crlf_blank_line_before_the_value_refuses_the_turn(
    kind, tail
):
    error = _parse_error(kind, f"Thought: t\nAction:\ntool_name: shell\n{tail}")
    assert "must start on its line or the next" in str(error)


@pytest.mark.parametrize("kind", ["simple", "react"])
def test_lines_indented_less_than_the_label_are_left_alone(kind):
    body = '{\n"path": "a.py",\n  "offset": 2\n}'
    text = "Thought: t\nAction:\n    tool_name: read_file\n    tool_input: " + body
    step, _, _ = _plan(kind, text)
    assert _only_input(step) == body
    assert _dispatched("read_file", body).model_dump()["offset"] == 2


@pytest.mark.parametrize("kind", ["simple", "react"])
def test_a_lone_brace_is_sent_and_refused_as_an_object_that_never_closes(kind):
    step, _, _ = _plan(kind, _kv_turn("shell", "{"))
    assert _only_input(step) == "{"
    assert "never closes" in str(_refusal("shell", "{"))


def test_the_remainder_reader_answers_none_without_a_key_value_block():
    from fairlib.modules.planning.simple_react_kv import (
        simple_react_kv_tool_input_remainder,
    )

    assert simple_react_kv_tool_input_remainder("just prose") is None
    assert simple_react_kv_tool_input_remainder(_kv_turn("x", "y")) == "y"


@pytest.mark.parametrize("kind", ["simple", "react"])
def test_a_field_line_indented_less_than_the_label_is_read_as_written(kind):
    text = "Thought: t\nAction:\n    tool_name: read_file\n    tool_input: path: a.py\noffset: 2"
    step, _, _ = _plan(kind, text)
    assert _only_input(step) == {"path": "a.py", "offset": "2"}


_MIXED_PATTERN = r'{"pattern": "\d+\b", "path": "."}'


def _json_call(kind: str, tool_input_json: str, thought: str = "look") -> str:
    action = f'{{"tool_name": "grep", "tool_input": {tool_input_json}}}'
    if kind == "multi":
        return f'{{"thought": "{thought}", "actions": [{action}]}}'
    return f'{{"thought": "{thought}", "action": {action}}}'


@pytest.mark.parametrize(
    ("kind", "trailing"),
    [
        ("simple", ""),
        ("react", ""),
        ("multi", ""),
        ("simple", "\nThat searches the code."),
        ("react", "\nThat searches the code."),
    ],
)
def test_a_json_tool_call_whose_tool_input_mixes_escapes_refuses_the_turn(
    kind, trailing
):
    error = _parse_error(kind, _json_call(kind, _MIXED_PATTERN) + trailing)
    assert "mixes literal backslashes" in str(error)


@pytest.mark.parametrize("kind", sorted(_PLANNERS))
def test_letter_escapes_in_the_thought_beside_a_literal_backslash_are_read(kind):
    text = _json_call(kind, r'{"pattern": "\d+", "path": "."}', thought=r"a\nb")
    step, _, _ = _plan(kind, text)
    assert _only_input(step) == {"pattern": r"\d+", "path": "."}


@pytest.mark.parametrize("kind", sorted(_PLANNERS))
def test_a_json_final_answer_mixing_escapes_keeps_the_lenient_read(kind):
    answer = r'"Line one\nThe root is \(x\)."'
    action = f'{{"tool_name": "final_answer", "tool_input": {answer}}}'
    text = (
        f'{{"thought": "t", "actions": [{action}]}}'
        if kind == "multi"
        else f'{{"thought": "t", "action": {action}}}'
    )
    step, _, _ = _plan(kind, text)
    assert isinstance(step, FinalAnswer)
    assert step.text == "Line one\nThe root is \\(x\\)."


@pytest.mark.parametrize("kind", sorted(_PLANNERS))
@pytest.mark.parametrize("mark", ["\ue000", "\ue001"])
def test_a_private_use_character_in_the_thought_does_not_switch_off_the_refusal(
    kind, mark
):
    error = _parse_error(kind, _json_call(kind, _MIXED_PATTERN, thought=f"note {mark}"))
    assert "mixes literal backslashes" in str(error)


@pytest.mark.parametrize("kind", sorted(_PLANNERS))
def test_a_model_written_private_use_escape_is_not_a_false_refusal(kind):
    text = _json_call(kind, r'{"pattern": "\d+", "path": "."}', thought=r"a \ue000 b")
    step, _, _ = _plan(kind, text)
    assert _only_input(step) == {"pattern": r"\d+", "path": "."}


@pytest.mark.parametrize("kind", ["react", "multi"])
def test_a_json_reply_nested_past_the_bound_is_the_typed_depth_refusal(kind):
    deep = "[" * 900 + "]" * 900
    error = _parse_error(
        kind, _json_call(kind, r'{"pattern": "\d\n", "path": ' + deep + "}")
    )
    assert "nesting too deep" in str(error)


def _plan_with_sanitizer(kind: str, text: str):
    planner = _PLANNERS[kind](
        llm=ReplyModel(text),
        tool_registry=_registry(),
        provider="test",
        stream=False,
        sanitizer_enabled=True,
    )
    return asyncio.run(planner.aplan([], "go"))


@pytest.mark.parametrize("kind", sorted(_PLANNERS))
@pytest.mark.parametrize(
    "shape",
    ["role", "role_then_fence", "fence_then_role", "degenerate_duplicate"],
)
def test_a_recovered_json_tool_call_whose_tool_input_mixes_escapes_is_refused(
    kind, shape
):
    call = _json_call(kind, _MIXED_PATTERN)
    text = {
        "role": f"assistant:\n{call}",
        "role_then_fence": f"assistant:\n```json\n{call}\n```",
        "fence_then_role": f"```json\nassistant:\n{call}\n```",
        "degenerate_duplicate": call + call,
    }[shape]
    with pytest.raises(PlannerParseError, match="mixes literal backslashes"):
        _plan_with_sanitizer(kind, text)


@pytest.mark.parametrize("kind", sorted(_PLANNERS))
def test_a_literal_backslash_in_the_thought_beside_a_letter_escape_in_tool_input_is_read(
    kind,
):
    text = _json_call(kind, r'{"pattern": "a\tb", "path": "."}', thought=r"x \d y")
    step, _, _ = _plan(kind, text)
    assert _only_input(step) == {"pattern": "a\tb", "path": "."}


def _plan_streaming(kind: str, text: str, stream: bool):
    planner = _PLANNERS[kind](
        llm=ReplyModel(text), tool_registry=_registry(), provider="test", stream=stream
    )
    return asyncio.run(planner.aplan([], "go"))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", ["simple", "react"])
@pytest.mark.parametrize(
    "call",
    [
        "tool_name: shell\ntool_input: ls\nFinal Answer: done",
        "tool_name: read_file\ntool_input: path: a.txt\nfinal answer: done",
        "tool_name: read_file\ntool_input:\n  path: a.txt\n  FINAL ANSWER: done",
    ],
)
def test_a_final_answer_line_after_tool_input_refuses_the_turn(kind, stream, call):
    """A foreign Final Answer: line is a format label: the response went on after tool_input."""
    text = f"Thought: t\nAction:\n{call}"
    with pytest.raises(PlannerParseError, match="'Final Answer:' line") as caught:
        _plan_streaming(kind, text, stream)
    assert "tool_name: final_answer" in str(caught.value)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", sorted(_PLANNERS))
@pytest.mark.parametrize(
    "text",
    [
        "Thought: I know it.\nFinal Answer: 42",
        "Final Answer: 42",
        "Thought: done\n  final answer: 42",
    ],
)
def test_a_final_answer_under_a_foreign_label_is_refused_with_the_own_format(
    kind, stream, text
):
    """A response that answers under Final Answer: is told the planner's own final-answer format."""
    with pytest.raises(PlannerParseError) as caught:
        _plan_streaming(kind, text, stream)
    message = str(caught.value)
    assert "under a 'Final Answer:' line" in message
    assert "final_answer" in message


@pytest.mark.parametrize("kind", ["simple", "react"])
def test_final_answer_text_in_a_thought_is_not_a_foreign_label(kind):
    """A Final Answer: line before the Action block is part of the thought."""
    text = (
        "Thought: checking\nFinal Answer: maybe 42\nAction:\n"
        "tool_name: final_answer\ntool_input: 42"
    )
    step = _plan_streaming(kind, text, False)
    assert isinstance(step, FinalAnswer)
    assert step.text == "42"
