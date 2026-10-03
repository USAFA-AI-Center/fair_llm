"""ToolExecutor's tool_input normalization: what is refused with the hint and what is delivered."""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import json
from typing import Annotated, Any, Deque, Dict, List, Literal, Optional, Tuple, Union

import pytest
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, Json, RootModel
from pydantic.dataclasses import dataclass as pydantic_dataclass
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
    assert caught.value.schema_hint == "    (no input)\n    Example call: {}"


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

    from fairlib.core.tool_input_schema import input_json_schema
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
    assert input_json_schema(schema)["additionalProperties"] is False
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


@pytest.mark.parametrize("schema", [_ByBoth, _Choices])
def test_a_field_read_under_two_spellings_is_refused_at_registration(schema):
    from fairlib.core.errors import ConfigurationError

    with pytest.raises(ConfigurationError, match=f"{schema.__name__}.path"):
        ToolRegistry().register_tool(_recording_tool("probe", schema))


class _Aliased(BaseModel):
    path: str = Field(alias="file_path")


class _OneChoice(BaseModel):
    path: str = Field(validation_alias=AliasChoices("file_path"))


@pytest.mark.parametrize(
    ("schema", "tool_input", "named"),
    [
        (_Aliased, {"path": "a", "file_path": "b"}, "'path'"),
        (_Aliased, {"file_path": "b", "path": "a"}, "'path'"),
        (_OneChoice, {"file_path": "a", "p": "b"}, "'p'"),
        (_Aliased, '{"path": "a", "file_path": "b"}', "'path'"),
        (_Aliased, {"path": "a"}, "'path'"),
        (_OneChoice, {"p": "a"}, "'p'"),
    ],
)
def test_a_field_is_read_only_under_its_wire_key_and_another_spelling_is_refused(
    schema, tool_input, named
):
    error = _refused(schema, tool_input)
    assert "does not declare" in str(error)
    assert named in str(error)
    assert '"file_path"' in error.schema_hint


@pytest.mark.parametrize(
    ("schema", "tool_input"),
    [(_Aliased, {"file_path": "a"}), (_OneChoice, {"file_path": "a"})],
)
def test_an_aliased_field_is_read_under_its_alias(schema, tool_input):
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


class _DeclaredJob(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cmd: str


class _DeclaredNested(BaseModel):
    """A schema with an open level declares extra at every level."""

    model_config = ConfigDict(extra="forbid")

    job: _DeclaredJob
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
        },
    )
    assert tool.received[0].either == _Other(name="n")
    tool, _ = _run(
        _DeclaredNested,
        {"job": {"cmd": "ls"}, "open_job": {"cmd": "c", "extra": 1}},
    )
    assert tool.received[0].open_job.model_dump() == {"cmd": "c", "extra": 1}
    assert "'job.sudo'" in str(
        _refused(_DeclaredNested, {"job": {"cmd": "ls", "sudo": True}})
    )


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


@pytest.mark.parametrize("text", ["[abc]+", '"quoted" phrase', "def add path: src"])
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


def test_a_deep_programmatic_input_is_refused_typed_under_a_small_recursion_limit():
    """A recursion limit below the depth is a typed refusal, never a raw RecursionError."""
    import sys

    given = _chain(150)
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(120)
    try:
        error = _refused(_Node, given)
    finally:
        sys.setrecursionlimit(limit)
    assert "cannot be read as a tool input" in str(error)
    assert "'child.child." in str(_refused(_Node, given))


def test_an_input_deeper_than_validation_takes_is_refused_typed():
    given: dict = {"name": "leaf"}
    for level in range(900):
        given = {"name": f"n{level}", "child": given}
    error = _refused(_Node, given)
    assert "nests deeper than 256 levels" in str(error)


class _Env(RootModel[Dict[str, str]]):
    """The environment variables to set."""


class _Jobs(RootModel[Dict[str, _Job]]):
    """Jobs by name."""


class _Text(RootModel[str]):
    """A line of text."""


@pytest.mark.parametrize("schema", [_Env, _Jobs, _Text])
def test_a_root_model_input_schema_is_refused_at_registration(schema):
    from fairlib.core.errors import ConfigurationError

    with pytest.raises(ConfigurationError, match="RootModel") as caught:
        ToolRegistry().register_tool(_recording_tool("probe", schema))
    assert "Tool 'probe' input_schema is refused" in str(caught.value)


class _WithRootFields(BaseModel):
    env: _Env
    jobs: _Jobs


def test_a_root_model_field_renders_and_reads_as_its_root_value():
    from fairlib.core.prompts import render_schema_example, render_schema_hint

    hint = render_schema_hint(_WithRootFields)
    assert "root" not in hint
    example = render_schema_example(_WithRootFields)
    tool, _ = _run(_WithRootFields, example)
    assert tool.received[0].env.root == {}
    tool, _ = _run(
        _WithRootFields, {"env": {"A": "1"}, "jobs": {"build": {"cmd": "make"}}}
    )
    assert tool.received[0].jobs.root["build"].cmd == "make"
    error = _refused(
        _WithRootFields, {"env": {}, "jobs": {"build": {"cmd": "make", "sudo": 1}}}
    )
    assert "'jobs.build.sudo'" in str(error)


class _ListRoot(RootModel[List[int]]):
    pass


def test_a_model_input_that_holds_no_object_is_refused_typed():
    error = _refused(GrepInput, _ListRoot([1]))
    assert "holds no object of fields" in str(error)


def test_a_payload_tool_takes_a_model_input_that_holds_no_object_as_json_text():
    tool, _ = _run(StringInput, _ListRoot([1, 2]))
    assert tool.received[0].input == "[1,2]"


class _TwoJobs(BaseModel):
    pair: Tuple[_Job, _Job]


class _JobOrMap(BaseModel):
    x: Union[_Job, Dict[str, str]]


class _OptionalContainers(BaseModel):
    maybe_jobs: Optional[List[_Job]] = None
    maybe_named: Optional[Dict[str, _Job]] = None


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
    model_config = ConfigDict(extra="forbid")

    x: Union[_DeclaredJob, _OpenTagged]
    either_open: Union[_DeclaredJob, _OpenJob, None] = None


def test_an_open_union_member_takes_extra_keys_when_it_is_a_member_that_validates():
    tool, _ = _run(_JobOrOpen, {"x": {"tag": "open", "extra": 1}})
    assert tool.received[0].x.model_dump() == {"tag": "open", "extra": 1}
    # The closed member refuses the extra key and the open one takes it, so
    # the union takes the input as the open member.
    tool, _ = _run(
        _JobOrOpen, {"x": {"cmd": "a"}, "either_open": {"cmd": "a", "extra": 1}}
    )
    assert tool.received[0].either_open == _OpenJob(cmd="a", extra=1)
    assert "'x.extra'" in str(_refused(_JobOrOpen, {"x": {"cmd": "a", "extra": 1}}))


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


# The key check reads the tool's input JSON Schema, so every shape pydantic
# normalizes (TypedDict order, dataclass config, JSON text, deques) is
# compared the way validation reads it.


class _Sub(BaseModel):
    x: int


class _OrderedTypedDict(TypedDict):
    a: int
    s: _Sub


class _WithOrderedTypedDict(BaseModel):
    td: _OrderedTypedDict


def test_a_typed_dict_written_out_of_order_is_compared_key_by_key():
    error = _refused(_WithOrderedTypedDict, {"td": {"s": {"x": 1, "junk": 2}, "a": 1}})
    assert "'td.s.junk'" in str(error)
    tool, _ = _run(_WithOrderedTypedDict, {"td": {"s": {"x": 1}, "a": 1}})
    assert tool.received[0].td == {"a": 1, "s": _Sub(x=1)}


@pydantic_dataclass(config=ConfigDict(extra="forbid"))
class _AliasedData:
    path: str = Field(alias="file")


@pydantic_dataclass(config=ConfigDict(extra="allow"))
class _OpenData:
    path: str


class _WithData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    aliased: Optional[_AliasedData] = None
    open_data: Optional[_OpenData] = None


def test_a_pydantic_dataclass_is_read_by_its_own_config():
    error = _refused(_WithData, {"aliased": {"path": "a"}})
    assert "'aliased.path'" in str(error)
    tool, _ = _run(_WithData, {"aliased": {"file": "a"}})
    assert tool.received[0].aliased.path == "a"
    tool, _ = _run(_WithData, {"open_data": {"path": "a", "mode": "fast"}})
    assert tool.received[0].open_data.mode == "fast"


class _WithJson(BaseModel):
    cfg: Json[_Sub]
    many: Json[List[_Sub]] = "[]"


@pytest.mark.parametrize(
    ("tool_input", "path"),
    [
        ({"cfg": '{"x": 1, "junk": 2}'}, "'cfg.junk'"),
        (
            {"cfg": '{"x": 1}', "many": '[{"x": 1}, {"x": 2, "junk": 3}]'},
            "'many.1.junk'",
        ),
        ({"cfg": '{"x": 1, "x": 2}'}, "repeats the key 'x'"),
    ],
)
def test_a_json_text_field_is_read_as_json_and_its_keys_compared(tool_input, path):
    assert path in str(_refused(_WithJson, tool_input))


def test_a_clean_json_text_field_is_read():
    tool, _ = _run(_WithJson, {"cfg": '{"x": 1}', "many": '[{"x": 2}]'})
    assert tool.received[0].many == [_Sub(x=2)]


class _WithDeque(BaseModel):
    items: Deque[_Sub]


def test_a_deques_members_are_compared():
    assert "'items.0.junk'" in str(
        _refused(_WithDeque, {"items": [{"x": 1, "junk": 2}]})
    )
    error = _refused(_WithDeque, {"items": collections.deque([{"x": 1, "junk": 2}])})
    assert "'items.0.junk'" in str(error)


class _TwoFieldsOneKey(BaseModel):
    src: str = Field(alias="dst")
    dst: str


def test_a_schema_where_two_fields_read_one_key_is_refused_at_registration():
    from fairlib.core.errors import ConfigurationError

    with pytest.raises(ConfigurationError, match="the key 'dst' is read by two fields"):
        ToolRegistry().register_tool(_recording_tool("probe", _TwoFieldsOneKey))


class _JobList(RootModel[List[_Job]]):
    """Jobs in order."""


class _WithJobList(BaseModel):
    jobs: _JobList


def test_a_root_model_list_field_renders_and_reads_as_its_root_value():
    from fairlib.core.prompts import render_schema_example, render_schema_hint

    hint = render_schema_hint(_WithJobList)
    assert "root" not in hint
    assert "jobs (array of object {cmd (string)}, required)" in hint
    tool, _ = _run(_WithJobList, render_schema_example(_WithJobList))
    assert tool.received[0].jobs.root == [_Job(cmd="[cmd]")]
    error = _refused(_WithJobList, {"jobs": [{"cmd": "a", "sudo": True}]})
    assert "'jobs.0.sudo'" in str(error)


def _fixture_schemas() -> list[type[BaseModel]]:
    """Every input schema this module declares that registration takes."""
    from fairlib.core.errors import ConfigurationError
    from fairlib.core.tool_input_schema import input_json_schema

    found = []
    for value in list(globals().values()):
        if not (isinstance(value, type) and issubclass(value, BaseModel)):
            continue
        try:
            input_json_schema(value)
        except ConfigurationError:
            continue
        found.append(value)
    return found


_SHIPPED_SCHEMAS = [
    GrepInput,
    ReadFileInput,
    CalculatorInput,
    ShellInput,
    CodeExecutionInput,
    WorkerSubtaskInput,
    StringInput,
]


def test_every_schema_accepts_its_own_example_call_as_text():
    """The catalog's example call is a call the executor takes, written as the model would copy it."""
    import importlib

    from fairlib.core.prompts import render_schema_example

    shipped = list(_SHIPPED_SCHEMAS)
    for module, name in (
        ("fairlib.modules.action.tools.rag_tool", "RAGQueryInput"),
        ("fairlib.modules.action.tools.grading_tool", "GradeEssayInput"),
        ("fairlib.modules.action.tools.grading_tool", "GradeCodeInput"),
        ("fairlib.modules.action.tools.builtin_tools.write_file", "WriteFileInput"),
        ("fairlib.modules.action.tools.builtin_tools.glob_tool", "GlobInput"),
        ("fairlib.modules.action.tools.builtin_tools.edit_file", "EditFileInput"),
        ("fairlib.modules.action.tools.builtin_tools.weather", "WeatherInput"),
        ("fairlib.modules.action.tools.builtin_tools.list_dir", "ListDirInput"),
        ("fairlib.modules.action.tools.advanced_calculus_tool", "CalculusInput"),
    ):
        shipped.append(getattr(importlib.import_module(module), name))
    schemas = shipped + _fixture_schemas()
    assert len(schemas) > 40
    for schema in schemas:
        example = render_schema_example(schema)
        tool, _ = _run(schema, example)
        assert len(tool.received) == 1, schema


def test_a_list_tool_input_is_refused_typed():
    error = _refused(GrepInput, [{"pattern": "a"}])
    assert "did not match its schema" in str(error)
    # Where the schema takes no array, pydantic refuses the array itself.
    error = _refused(GrepInput, [{"pattern": "a", "junk": 1}])
    assert "valid dictionary" in str(error)
    assert "junk" not in str(error)


class _AliasedOther(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    path_field: str = Field(alias="path")


def test_a_model_of_another_class_is_read_by_the_keys_it_dumps_by_alias():
    tool, _ = _run(ReadFileInput, _AliasedOther(path_field="a.txt"))
    assert tool.received[0].path == "a.txt"


_FENCE = "`" * 3


@pytest.mark.parametrize(
    "text",
    [
        _FENCE + 'json\n{"pattern": "def add"}\n' + _FENCE,
        _FENCE + "\ndef add\n" + _FENCE,
        _FENCE + '{"pattern": "x"}' + _FENCE,
        "  " + _FENCE + "python\nprint(1)\n" + _FENCE + "  ",
    ],
)
def test_a_fenced_tool_input_is_refused_with_the_hint(text):
    error = _refused(GrepInput, text)
    assert "wrapped in a code fence" in str(error)


def test_the_fenced_input_refusal_asks_for_the_one_taught_shape():
    """The refusal names the catalog's JSON object, never a second call shape."""
    error = _refused(GrepInput, _FENCE + "\ndef add\n" + _FENCE)
    assert "send a JSON object with the fields below" in str(error)
    assert "value itself" not in str(error)


def test_one_json_string_literal_is_its_value_for_a_single_text_field():
    tool, _ = _run(StringInput, '"def add(a, b): return a + b"')
    assert tool.received[0].input == "def add(a, b): return a + b"
    tool, _ = _run(GrepInput, '"line\\nbreak"')
    assert tool.received[0].pattern == "line\nbreak"
    # Literal backslashes mixed with a letter escape are not one reading.
    tool, _ = _run(GrepInput, '"\\d+\\n"')
    assert tool.received[0].pattern == '"\\d+\\n"'


def test_one_json_string_literal_for_several_required_fields_is_refused():
    error = _refused(CodeExecutionInput, '"def add(a, b): return a + b"')
    assert "one quoted string" in str(error)


def test_a_refused_input_schema_reached_past_registration_fails_the_call():
    """A registry that stored the tool without register_tool's checks: the call fails, not as an input error."""
    from fairlib.core.errors import ToolInvocationError

    tool = _recording_tool("probe", _Env)
    registry = ToolRegistry()
    registry._register_tool(tool)
    with pytest.raises(ToolInvocationError) as caught:
        asyncio.run(ToolExecutor(registry).aexecute("probe", {"A": "1"}))
    assert not isinstance(caught.value, ToolInputValidationError)
    assert "RootModel" in str(caught.value)
    assert tool.received == []


# Text is wrapped only into a single plain-text field, and every wrapped
# value is key-checked like an object.


class _JsonItem(BaseModel):
    n: int


class _JsonItems(BaseModel):
    items: Json[List[_JsonItem]]


@pytest.mark.parametrize(
    "text",
    ['[{"n": 1, "zz": 2}]', '"[{\\"n\\": 1, \\"zz\\": 2}]"', '[{"n": 1}]'],
)
def test_text_for_a_single_json_field_is_refused_as_plain_text(text):
    error = _refused(_JsonItems, text)
    assert "is plain text" in str(error) or "one quoted string" in str(error)


def test_the_json_field_takes_its_text_in_an_object_and_checks_its_keys():
    tool, _ = _run(_JsonItems, {"items": '[{"n": 1}]'})
    assert tool.received[0].items == [_JsonItem(n=1)]
    error = _refused(_JsonItems, {"items": '[{"n": 1, "zz": 2}]'})
    assert "'items.0.zz'" in str(error)


class _MaybeText(BaseModel):
    q: Optional[str] = None


def test_a_single_optional_text_field_takes_bare_text():
    tool, _ = _run(_MaybeText, "find the thing")
    assert tool.received[0].q == "find the thing"


class _Count(BaseModel):
    count: int


@pytest.mark.parametrize(
    ("schema", "text"), [(CodeExecutionInput, "print(1)"), (_Count, "three")]
)
def test_bare_text_with_no_plain_text_target_is_refused_with_the_hint(schema, text):
    error = _refused(schema, text)
    assert "is plain text" in str(error)


class _ValidationOnlyOther(BaseModel):
    text: str = Field(validation_alias="pattern")


def test_a_model_of_another_class_is_read_under_its_wire_keys():
    """The key a field is read by, not the name it dumps by, is what the model would write."""
    tool, _ = _run(GrepInput, _ValidationOnlyOther(pattern="needle"))
    assert tool.received[0].pattern == "needle"


def test_an_object_where_a_field_takes_text_is_refused_naming_the_field():
    """Pydantic's own refusal (string_type), named by the field, with the schema hint."""
    error = _refused(GrepInput, {"pattern": {"regex": "a", "flags": "i"}})
    assert "'pattern': Input should be a valid string" in str(error)
    assert '"pattern"' in error.schema_hint


def test_a_mapping_that_is_not_a_dict_is_refused_never_read():
    import types

    error = _refused(GrepInput, types.MappingProxyType({"pattern": "a"}))
    assert "mappingproxy value" in str(error)
