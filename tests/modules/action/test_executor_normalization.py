"""ToolExecutor's tool_input normalization: what is refused with the hint and what is delivered."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple, Union

import pytest
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, RootModel
from typing_extensions import TypedDict

from fairlib.core.errors import ToolInputValidationError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import Action
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.builtin_tools.grep_tool import GrepInput
from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileInput
from fairlib.modules.action.tools.builtin_tools.safe_calculator import CalculatorInput
from fairlib.modules.action.tools.builtin_tools.shell_tool import ShellInput
from fairlib.modules.action.tools.code_execution_tool import CodeExecutionInput
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.worker_tool import WorkerSubtaskInput


class _PairInput(BaseModel):
    a: str
    b: str


def _recording_tool(tool_name: str, schema: type[BaseModel]) -> Any:
    """A tool on schema that records every validated input it receives."""

    class _Recorder(AbstractTool):
        name = tool_name
        description = f"Records its {schema.__name__} input."
        input_schema = schema
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        def __init__(self) -> None:
            self.received: list[BaseModel] = []

        async def acall(self, tool_input: BaseModel) -> ToolOutput:
            self.received.append(tool_input)
            return TextResult(result="ran")

    return _Recorder()


def _run(schema: type[BaseModel], tool_input: object) -> tuple[Any, str]:
    tool = _recording_tool("probe", schema)
    registry = ToolRegistry()
    registry.register_tool(tool)
    observation = asyncio.run(ToolExecutor(registry).aexecute("probe", tool_input))
    return tool, observation


def _refused(schema: type[BaseModel], tool_input: object) -> ToolInputValidationError:
    tool = _recording_tool("probe", schema)
    registry = ToolRegistry()
    registry.register_tool(tool)
    with pytest.raises(ToolInputValidationError) as caught:
        asyncio.run(ToolExecutor(registry).aexecute("probe", tool_input))
    assert tool.received == []
    assert caught.value.tool_name == "probe"
    assert caught.value.schema_hint is not None
    assert "Example call:" in caught.value.schema_hint
    return caught.value


# Refused with the schema hint; the tool never runs.


def test_a_shell_dict_that_fails_the_schema_is_refused_not_run_as_a_command():
    _refused(ShellInput, {"command": "echo hi", "timeout": 10**400})


@pytest.mark.parametrize(
    "tool_input",
    [{"path": "x", "offset": "ten"}, '{"path": "x", "offset": "ten"}'],
)
def test_a_read_file_object_with_a_bad_field_is_refused(tool_input: object):
    _refused(ReadFileInput, tool_input)


@pytest.mark.parametrize(
    ("schema", "text"),
    [
        (ReadFileInput, "path:run_checks.py"),
        (ReadFileInput, "path:."),
        (ReadFileInput, "path='x' offset=0 limit=None"),
        (GrepInput, "pattern: def"),
        (GrepInput, "pattern='**/*.py'"),
        (GrepInput, 'pattern="Traceback|error", path="", glob="**/*.py"'),
        (ShellInput, "timeout=5 sleep 1"),
        (StringInput, "input: hello"),
    ],
)
def test_text_written_as_the_schemas_own_fields_is_refused(schema, text: str):
    error = _refused(schema, text)
    assert "field=value" in str(error)
    assert error.raw_output == text


def test_a_misnamed_dict_for_a_single_field_schema_is_refused():
    _refused(CalculatorInput, {"expr": "2+2"})


def test_a_misnamed_dict_for_a_worker_subtask_is_refused():
    _refused(WorkerSubtaskInput, {"task": "summarize the report"})


def test_a_string_input_object_with_a_non_text_input_is_refused():
    _refused(StringInput, {"input": {"series": [1, 2]}})


def test_a_raw_code_string_for_a_two_field_schema_is_refused():
    _refused(CodeExecutionInput, "def add(a, b):\n    return a + b\n")


def test_a_json_string_for_a_multi_required_schema_keeps_pydantics_message():
    error = _refused(_PairInput, '{"a": "only-a"}')
    assert "b" in str(error)
    assert "Field required" in str(error)


# Delivered.


def test_a_string_input_tool_receives_a_json_object_as_text():
    payload = {"data": {"x": [1, 2], "y": [3, 4]}}
    tool, _ = _run(StringInput, payload)
    assert json.loads(tool.received[0].input) == payload


def test_a_string_input_tool_receives_a_json_object_string_verbatim():
    text = '{"data": {"x": [1, 2]}}'
    tool, _ = _run(StringInput, text)
    assert tool.received[0].input == text


@pytest.mark.parametrize(
    "command",
    ["timeout 5 sleep 1", "command -v python3", "PATH=/x cmd", "ls -la", "FOO=bar ls"],
)
def test_free_text_commands_are_wrapped_verbatim(command: str):
    tool, _ = _run(ShellInput, command)
    assert tool.received[0].command == command
    assert tool.received[0].timeout is None


@pytest.mark.parametrize(
    ("schema", "text", "field"),
    [
        (ReadFileInput, "run_checks.py", "path"),
        (CalculatorInput, "2+2*3", "expression"),
        (CalculatorInput, "x = 3", "expression"),
        (WorkerSubtaskInput, "summarize the report in two lines", "subtask"),
    ],
)
def test_bare_values_are_wrapped_into_the_single_text_target(schema, text, field):
    tool, _ = _run(schema, text)
    assert getattr(tool.received[0], field) == text


def test_a_matching_dict_is_validated_directly():
    tool, _ = _run(ReadFileInput, {"path": "a.py", "offset": 2})
    assert tool.received[0].path == "a.py"
    assert tool.received[0].offset == 2


# What the model reads.


def test_the_batch_observation_of_a_refusal_carries_the_hint():
    tool = _recording_tool("read_file", ReadFileInput)
    registry = ToolRegistry()
    registry.register_tool(tool)
    results = asyncio.run(
        ToolExecutor(registry).aexecute_batch(
            [Action(tool_name="read_file", tool_input="path:run_checks.py")]
        )
    )
    assert tool.received == []
    assert results[0].succeeded is False
    assert "Expected input for" in results[0].observation
    assert "Example call" in results[0].observation


@pytest.mark.parametrize(
    ("schema", "text"),
    [
        (CalculatorInput, '{"expression": "integral(1/(x**200 + 1), x, 0, 1")}'),
        (ReadFileInput, "{'path': 'run_checks.py', 'offset': 0"),
        (StringInput, '{"input": "hello"'),
    ],
)
def test_broken_json_keyed_by_a_declared_field_is_refused(schema, text: str):
    error = _refused(schema, text)
    assert "not valid JSON" in str(error)
    assert error.raw_output == text


@pytest.mark.parametrize(
    ("schema", "text", "field"),
    [
        (ShellInput, "{ ls; echo done; }", "command"),
        (StringInput, '{"data": [1, 2', "input"),
        (CalculatorInput, "{2 + 3}", "expression"),
    ],
)
def test_brace_text_that_is_not_a_broken_schema_object_is_wrapped(
    schema, text: str, field: str
):
    tool, _ = _run(schema, text)
    assert getattr(tool.received[0], field) == text


class _AliasedInput(BaseModel):
    """Two required fields, one written under an alias only."""

    file_path: str = Field(alias="path")
    mode: str


@pytest.mark.parametrize("text", ["path=x.py mode=r", "path: x.py\nmode: r"])
def test_text_written_under_a_field_alias_is_refused(text: str):
    error = _refused(_AliasedInput, text)
    assert "field=value" in str(error)
    assert error.schema_hint


def test_broken_json_keyed_by_a_field_alias_is_refused():
    error = _refused(_AliasedInput, '{"path": "x.py", "mode": ')
    assert "not valid JSON" in str(error)
    assert error.schema_hint


@pytest.mark.parametrize(
    ("schema", "text", "expected"),
    [
        (GrepInput, r'{"pattern": "\d+", "path": "."}', {"pattern": r"\d+"}),
        (ReadFileInput, r'{"path": "C:\dir\x.py"}', {"path": r"C:\dir\x.py"}),
        (ShellInput, r'{"command": "echo \$HOME"}', {"command": r"echo \$HOME"}),
    ],
)
def test_a_json_object_with_an_invalid_escape_is_read_like_the_planners_read_it(
    schema, text: str, expected: dict
):
    tool, _ = _run(schema, text)
    received = tool.received[0]
    for field, value in expected.items():
        assert getattr(received, field) == value


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ('{"command": ' + "[" * 10000, "nesting too deep"),
        ('{"command": "ls", "timeout": ' + "9" * 5000 + "}", "number is too long"),
        ('{"command": "ls", "command": "rm -rf x"}', "repeats the key 'command'"),
        ("{ command: ls }", "not valid JSON"),
        ('{"command": "ls"} && rm x', "text follows the JSON object"),
        ('{\n  "command": "ls -la",\n  "timeout": 5,\n}', "not valid JSON"),
        ('{"command": "ls"}\nThat lists the files.', "text follows the JSON object"),
        (r'{"command": "grep -E \d+\b x"}', "mixes literal backslashes"),
    ],
)
def test_json_the_decoder_refuses_or_with_text_after_it_is_refused_typed(
    text: str, reason: str, caplog
):
    with caplog.at_level("DEBUG"):
        error = _refused(ShellInput, text)
    assert "not one JSON object the tool can read" in str(error)
    assert reason in str(error)
    assert error.raw_output == text
    assert not [r for r in caplog.records if r.levelname == "ERROR"]


@pytest.mark.parametrize(
    ("schema", "text"),
    [
        (ShellInput, "\ncommand=ls\nrm -rf build"),
        (ReadFileInput, "  path=x.py"),
    ],
)
def test_a_field_rendering_after_leading_whitespace_is_refused(schema, text: str):
    error = _refused(schema, text)
    assert "field=value" in str(error)


@pytest.mark.parametrize(
    "text",
    [
        '{"command" : "ls", "timeout": ',
        '{\n  "command"\n  : "rm -rf out",\n  "timeout": 5',
    ],
)
def test_broken_json_with_space_between_a_key_and_its_colon_is_refused(text: str):
    error = _refused(ShellInput, text)
    assert "not valid JSON" in str(error)


class _AliasOnlyInput(BaseModel):
    """One field the schema accepts only under its alias."""

    path: str = Field(alias="file")


def test_an_alias_only_field_is_accepted_under_its_alias_and_named_by_it():
    tool, _ = _run(_AliasOnlyInput, '{"file": "a.txt"}')
    assert tool.received[0].path == "a.txt"
    tool, _ = _run(_AliasOnlyInput, {"file": "b.txt"})
    assert tool.received[0].path == "b.txt"
    tool, _ = _run(_AliasOnlyInput, "c.txt")
    assert tool.received[0].path == "c.txt"


def test_an_alias_only_field_under_its_name_is_refused_with_a_hint_naming_the_alias():
    error = _refused(_AliasOnlyInput, '{"path": "a.txt"}')
    assert error.schema_hint is not None
    assert "file (string, required)" in error.schema_hint
    assert '{"file": "[file]"}' in error.schema_hint
    assert "path (" not in error.schema_hint


@pytest.mark.parametrize(
    ("schema", "text"),
    [
        (GrepInput, r'{"pattern": "\d+\b", "path": "."}'),
        (GrepInput, r'{"pattern": "\bdef\s+add\b", "path": "src"}'),
        (ReadFileInput, r'{"path": "C:\dir\new.txt"}'),
    ],
)
def test_literal_backslashes_beside_letter_escapes_are_refused_not_decoded(
    schema, text: str
):
    error = _refused(schema, text)
    assert "mixes literal backslashes" in str(error)


@pytest.mark.parametrize("schema", [ShellInput, GrepInput, ReadFileInput])
@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_a_blank_string_for_a_schema_with_a_required_field_is_refused(schema, text):
    error = _refused(schema, text)
    assert "is empty" in str(error)


class _NoFieldInput(BaseModel):
    """A tool that takes no input."""


def test_a_blank_string_for_a_schema_with_no_required_field_is_a_no_argument_call():
    tool, _ = _run(_NoFieldInput, "")
    assert tool.received == [_NoFieldInput()]


@pytest.mark.parametrize(
    ("schema", "tool_input", "key"),
    [
        (GrepInput, {"pattern": "TODO", "file_glob": "*.py"}, "file_glob"),
        (GrepInput, '{"pattern": "TODO", "file_glob": "*.py"}', "file_glob"),
        (StringInput, {"input": "x", "other": 1}, "other"),
    ],
)
def test_a_key_the_tool_does_not_declare_is_refused_never_dropped(
    schema, tool_input, key: str
):
    error = _refused(schema, tool_input)
    assert "does not declare" in str(error)
    assert repr(key) in str(error)


@pytest.mark.parametrize("tool_input", [{"x": 1}, '{"x": 1}'])
def test_a_key_given_to_a_tool_that_takes_no_input_is_refused(tool_input):
    tool = _recording_tool("probe", _NoFieldInput)
    registry = ToolRegistry()
    registry.register_tool(tool)
    with pytest.raises(ToolInputValidationError) as caught:
        asyncio.run(ToolExecutor(registry).aexecute("probe", tool_input))
    assert tool.received == []
    assert "'x'" in str(caught.value)
    assert caught.value.schema_hint == "    (no input)"


def test_a_payload_tool_receives_an_object_without_the_input_key_as_json_text():
    tool, _ = _run(StringInput, {"a": 1, "b": [2]})
    assert json.loads(tool.received[0].input) == {"a": 1, "b": [2]}


class _OpenBagInput(BaseModel):
    """No declared fields, and every key allowed: the tool decides on them."""

    model_config = ConfigDict(extra="allow")


def test_an_open_bag_schema_takes_any_key():
    tool, _ = _run(_OpenBagInput, {"anything": 1})
    assert tool.received[0].model_dump() == {"anything": 1}


class _FieldedBagInput(BaseModel):
    """Declared fields, and a declaration that other keys are taken too."""

    model_config = ConfigDict(extra="allow")

    query: str


def test_a_schema_declaring_extra_allow_takes_keys_it_does_not_name():
    tool, _ = _run(_FieldedBagInput, {"query": "x", "limit": 3})
    assert tool.received[0].model_dump() == {"query": "x", "limit": 3}


def test_an_mcp_tools_schema_refuses_undeclared_keys_and_its_field_text():
    from unittest.mock import MagicMock

    from fairlib.core.interfaces.tools import accepts_undeclared_keys
    from fairlib.modules.mcp.client.mcp_tool_adapter import MCPToolAdapter

    client = MagicMock()
    client.name = "search"
    adapter = MCPToolAdapter(
        client,
        {
            "name": "search",
            "description": "Search.",
            "inputSchema": {
                "properties": {"file-path": {"type": "string"}},
                "required": ["file-path"],
            },
        },
    )
    schema = adapter.input_schema
    assert not accepts_undeclared_keys(schema)
    error = _refused(schema, {"file-path": "a.txt", "extra": 1})
    assert "extra" in str(error)
    error = _refused(schema, "file-path: a.txt")
    assert "field=value" in str(error)


class _OtherModel(BaseModel):
    pattern: str
    delete_all: bool = True


def test_a_model_of_another_class_is_checked_like_the_object_it_holds():
    error = _refused(GrepInput, _OtherModel(pattern="a"))
    assert "'delete_all'" in str(error)


class _ByBoth(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    path: str = Field(alias="file_path")


class _Choices(BaseModel):
    path: str = Field(validation_alias=AliasChoices("file_path", "p"))


@pytest.mark.parametrize(
    ("schema", "tool_input", "named"),
    [
        (_ByBoth, {"path": "a", "file_path": "b"}, "'path' and 'file_path'"),
        (_ByBoth, {"file_path": "b", "path": "a"}, "'file_path' and 'path'"),
        (_Choices, {"file_path": "a", "p": "b"}, "'file_path' and 'p'"),
        (_ByBoth, '{"path": "a", "file_path": "b"}', "'path' and 'file_path'"),
    ],
)
def test_one_field_under_two_spellings_is_refused_naming_both(
    schema, tool_input, named
):
    error = _refused(schema, tool_input)
    assert "two spellings" in str(error)
    assert named in str(error)


@pytest.mark.parametrize(
    ("schema", "tool_input"),
    [(_ByBoth, {"path": "a"}), (_ByBoth, {"file_path": "a"}), (_Choices, {"p": "a"})],
)
def test_one_spelling_of_a_field_is_read(schema, tool_input):
    tool, _ = _run(schema, tool_input)
    assert tool.received[0].path == "a"


class _Job(BaseModel):
    cmd: str


class _OpenJob(BaseModel):
    model_config = ConfigDict(extra="allow")

    cmd: str


class _Other(BaseModel):
    name: str


class _Nested(BaseModel):
    job: _Job
    jobs: list[_Job] = []
    maybe: Optional[_Job] = None
    named: dict[str, _Job] = {}
    either: Union[_Job, _Other, None] = None
    open_job: Optional[_OpenJob] = None


@pytest.mark.parametrize(
    ("tool_input", "path"),
    [
        ({"job": {"cmd": "ls", "sudo": True}}, "'job.sudo'"),
        (
            {"job": {"cmd": "ls"}, "jobs": [{"cmd": "a"}, {"cmd": "b", "as_root": 1}]},
            "'jobs.1.as_root'",
        ),
        ({"job": {"cmd": "ls"}, "maybe": {"cmd": "a", "x": 1}}, "'maybe.x'"),
        ({"job": {"cmd": "ls"}, "named": {"k": {"cmd": "a", "y": 1}}}, "'named.k.y'"),
        ({"job": {"cmd": "ls"}, "either": {"cmd": "a", "z": 1}}, "'either.z'"),
        ('{"job": {"cmd": "ls", "sudo": true}}', "'job.sudo'"),
    ],
)
def test_an_undeclared_key_in_a_nested_model_is_refused_naming_its_path(
    tool_input, path
):
    error = _refused(_Nested, tool_input)
    assert path in str(error)


def test_a_clean_nested_input_and_an_open_nested_model_are_read():
    tool, _ = _run(
        _Nested,
        {
            "job": {"cmd": "ls"},
            "jobs": [{"cmd": "a"}],
            "named": {"k": {"cmd": "b"}},
            "either": {"name": "n"},
            "open_job": {"cmd": "c", "extra": 1},
        },
    )
    assert tool.received[0].open_job.model_dump() == {"cmd": "c", "extra": 1}


def test_a_refusal_names_a_bounded_key_and_counts_the_rest():
    long_key = "k" * 500
    keys = {"pattern": "x", long_key: 1}
    keys.update({f"extra{index}": index for index in range(5000)})
    error = _refused(GrepInput, keys)
    message = str(error)
    assert "and 4993 more" in message
    assert long_key not in message
    assert len(message) < 2000


@pytest.mark.parametrize(
    ("schema", "text", "reason"),
    [
        (GrepInput, '{"regex": "TODO", "path": "src",}', "not valid JSON"),
        (GrepInput, '{"query": "TODO"} and more', "text follows the JSON object"),
        (_AliasOnlyInput, '{"file_path": "a",}', "not valid JSON"),
    ],
)
def test_broken_json_keyed_by_any_quoted_key_is_refused(schema, text, reason):
    error = _refused(schema, text)
    assert reason in str(error)


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ('"pattern": "def add"', "without the JSON object's braces"),
        ("'pattern': 'def add'", "without the JSON object's braces"),
        ('[{"pattern": "def add"}]', "a JSON array"),
        ('[ {"pattern": "def add"}, {"pattern": "x"}]', "a JSON array"),
        ("Pattern: def add", "field=value"),
        ("PATTERN=def add", "field=value"),
    ],
)
def test_the_fields_in_a_loose_shape_are_refused_not_run_as_a_value(text, reason):
    error = _refused(GrepInput, text)
    assert reason in str(error)


@pytest.mark.parametrize("text", ["[abc]+", '"quoted phrase"', "def add path: src"])
def test_a_value_that_only_looks_like_json_or_holds_a_field_name_is_the_value(text):
    tool, _ = _run(GrepInput, text)
    assert tool.received[0].pattern == text


class _Move(BaseModel):
    src: str
    dst: str


class _Delete(BaseModel):
    path: str


class _UnionOp(BaseModel):
    op: Union[_Move, _Delete]


class _KindA(BaseModel):
    kind: Literal["a"]
    x: int
    inner: Optional[_Job] = None


class _KindB(BaseModel):
    kind: Literal["b"]
    y: int


class _Discriminated(BaseModel):
    op: Annotated[Union[_KindA, _KindB], Field(discriminator="kind")]


class _Pair(BaseModel):
    pair: Tuple[_Move, _Delete]


class _Annotated(BaseModel):
    job: Annotated[_Job, Field(description="The job.")]


class _Keyed(BaseModel):
    by_id: Dict[int, _Job]


class _TypedJob(TypedDict):
    cmd: str


class _WithTypedDict(BaseModel):
    job: _TypedJob


@dataclasses.dataclass
class _PlainJob:
    cmd: str


class _WithDataclass(BaseModel):
    job: _PlainJob


@pytest.mark.parametrize(
    ("schema", "tool_input", "path"),
    [
        (_UnionOp, {"op": {"path": "a", "src": "b", "dst": "c"}}, "'op.path'"),
        (_UnionOp, {"op": {"path": "a", "src": "b"}}, "'op.src'"),
        (_Discriminated, {"op": {"kind": "a", "x": 1, "zz": 2}}, "'op.zz'"),
        (
            _Discriminated,
            {"op": {"kind": "a", "x": 1, "inner": {"cmd": "ls", "sudo": True}}},
            "'op.inner.sudo'",
        ),
        (
            _Pair,
            {"pair": [{"src": "a", "dst": "b", "q": 1}, {"path": "p"}]},
            "'pair.0.q'",
        ),
        (_Annotated, {"job": {"cmd": "ls", "sudo": True}}, "'job.sudo'"),
        (_Keyed, {"by_id": {"1": {"cmd": "ls", "sudo": True}}}, "'by_id.1.sudo'"),
        (_WithTypedDict, {"job": {"cmd": "ls", "sudo": True}}, "'job.sudo'"),
        (_WithDataclass, {"job": {"cmd": "ls", "sudo": True}}, "'job.sudo'"),
    ],
)
def test_a_key_the_chosen_model_does_not_declare_is_refused(schema, tool_input, path):
    error = _refused(schema, tool_input)
    assert path in str(error)


def test_each_union_member_takes_its_own_keys():
    tool, _ = _run(_UnionOp, {"op": {"path": "a"}})
    assert tool.received[0].op == _Delete(path="a")
    tool, _ = _run(_UnionOp, {"op": {"src": "a", "dst": "b"}})
    assert tool.received[0].op == _Move(src="a", dst="b")


class _Node(BaseModel):
    name: str
    child: Optional["_Node"] = None


def _chain(depth: int) -> dict:
    given: dict = {"name": "leaf", "extra": 1}
    for level in range(depth):
        given = {"name": f"n{level}", "child": given}
    return given


def test_a_deep_programmatic_input_is_walked_without_recursion():
    """The walk keeps its own stack, so a recursion limit below the depth does not stop it."""
    import sys

    from fairlib.core.prompts.schema_render import input_key_refusals

    given = _chain(150)
    validated = _Node.model_validate(given)
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(80)
    try:
        refusals = input_key_refusals(given, validated)
    finally:
        sys.setrecursionlimit(limit)
    assert refusals.undeclared == (".".join(["child"] * 150 + ["extra"]),)
    assert "'child.child." in str(_refused(_Node, given))


def test_an_input_deeper_than_validation_takes_is_refused_typed():
    error = _refused(_Node, _chain(900))
    assert "did not match its schema" in str(error)


class _Env(RootModel[Dict[str, str]]):
    """The environment variables to set."""


class _Jobs(RootModel[Dict[str, _Job]]):
    """Jobs by name."""


class _Text(RootModel[str]):
    """A line of text."""


def test_a_root_model_schema_takes_its_root_value():
    tool, _ = _run(_Env, {"A": "1", "B": "2"})
    assert tool.received[0].root == {"A": "1", "B": "2"}
    tool, _ = _run(_Env, '{"A": "1"}')
    assert tool.received[0].root == {"A": "1"}
    tool, _ = _run(_Text, "hello there")
    assert tool.received[0].root == "hello there"


def test_a_root_model_walks_the_models_it_holds():
    error = _refused(_Jobs, {"build": {"cmd": "make", "sudo": True}})
    assert "'build.sudo'" in str(error)


def test_a_root_model_renders_its_root_value_not_a_root_field():
    from fairlib.core.prompts import render_schema_hint

    hint = render_schema_hint(_Env)
    assert "root" not in hint
    assert "(the input is one object value, not fields)" in hint
    assert "Example call: {}" in hint


class _ListRoot(RootModel[List[int]]):
    pass


def test_a_model_input_that_holds_no_object_is_refused_typed():
    error = _refused(GrepInput, _ListRoot([1]))
    assert "holds no object of fields" in str(error)


def test_a_payload_tool_takes_a_model_input_that_holds_no_object_as_json_text():
    tool, _ = _run(StringInput, _ListRoot([1, 2]))
    assert tool.received[0].input == "[1,2]"


def test_the_key_comparison_lives_in_core_and_names_both_spellings():
    from fairlib.core.prompts.schema_render import input_key_refusals

    clean = input_key_refusals({"path": "a"}, _ByBoth(path="a"))
    assert not clean
    refusals = input_key_refusals(
        {"path": "a", "file_path": "b"}, _ByBoth.model_validate({"file_path": "b"})
    )
    assert refusals.repeated == (("path", "file_path"),)


class _TwoJobs(BaseModel):
    pair: Tuple[_Job, _Job]


class _JobOrMap(BaseModel):
    x: Union[_Job, Dict[str, str]]


class _OptionalContainers(BaseModel):
    maybe_jobs: Optional[List[_Job]] = None
    maybe_named: Optional[Dict[str, _Job]] = None
    either_open: Union[_Job, _OpenJob, None] = None


@pytest.mark.parametrize(
    ("schema", "tool_input", "path"),
    [
        (
            _TwoJobs,
            {"pair": [{"cmd": "a", "sudo": True}, {"cmd": "b"}]},
            "'pair.0.sudo'",
        ),
        (_JobOrMap, {"x": {"cmd": "a", "sudo": 1}}, "'x.sudo'"),
        (
            _OptionalContainers,
            {"maybe_jobs": [{"cmd": "a", "sudo": 1}]},
            "'maybe_jobs.0.sudo'",
        ),
        (
            _OptionalContainers,
            {"maybe_named": {"k": {"cmd": "a", "sudo": 1}}},
            "'maybe_named.k.sudo'",
        ),
    ],
)
def test_a_key_under_a_fixed_tuple_a_union_with_a_map_or_an_optional_container_is_refused(
    schema, tool_input, path
):
    assert path in str(_refused(schema, tool_input))


def test_a_map_member_of_a_union_takes_its_own_keys():
    tool, _ = _run(_JobOrMap, {"x": {"a": "1", "b": "2"}})
    assert tool.received[0].x == {"a": "1", "b": "2"}


class _OpenTagged(BaseModel):
    model_config = ConfigDict(extra="allow")

    tag: Literal["open"]


class _JobOrOpen(BaseModel):
    x: Union[_Job, _OpenTagged]


def test_an_open_union_member_takes_extra_keys_only_when_it_is_the_one_chosen():
    tool, _ = _run(_JobOrOpen, {"x": {"tag": "open", "extra": 1}})
    assert tool.received[0].x.model_dump() == {"tag": "open", "extra": 1}
    # Validation chooses the closed member here, so the extra key is refused.
    assert "'either_open.extra'" in str(
        _refused(_OptionalContainers, {"either_open": {"cmd": "a", "extra": 1}})
    )


def test_a_lone_bracket_is_free_text_never_an_index_error():
    for text in ("[", "[ "):
        tool, _ = _run(GrepInput, text)
        assert tool.received[0].pattern == text


def test_a_quoted_undeclared_key_and_a_colon_is_free_text():
    tool, _ = _run(GrepInput, '"hello": world')
    assert tool.received[0].pattern == '"hello": world'


def test_the_longest_declared_key_opens_a_broken_call():
    from fairlib.core.prompts.schema_render import ToolInputShape, read_tool_input_text

    class _PathFirst(BaseModel):
        path: str
        path_glob: str = "*"

    assert (
        read_tool_input_text('{path_glob: "*.py"', _PathFirst).shape
        is ToolInputShape.BROKEN_OBJECT
    )
