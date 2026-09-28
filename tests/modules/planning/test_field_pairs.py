"""The text planners' reader of field=value and field: value tool_input text."""

from __future__ import annotations

import time
from typing import Optional

import pytest
from pydantic import BaseModel, ConfigDict, Field

from fairlib.core.interfaces.tools import StringInput
from fairlib.modules.action.tools.builtin_tools.edit_file import EditFileInput
from fairlib.modules.action.tools.builtin_tools.grep_tool import GrepInput
from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileInput
from fairlib.modules.action.tools.builtin_tools.safe_calculator import CalculatorInput
from fairlib.modules.action.tools.builtin_tools.shell_tool import ShellInput
from fairlib.modules.planning.kv_repair import read_field_pairs


class _ProbeInput(BaseModel):
    host: str = Field(description="Target host.")
    port: int = Field(description="Target port.")
    timeout_s: float = Field(default=2.0, description="Probe timeout.")


class _PersonInput(BaseModel):
    name: str
    notes: str
    active: bool


class _FetchInput(BaseModel):
    url: str


class _AliasInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    path: str = Field(alias="file_path")
    mode: str = "r"


class _AliasOnlyInput(BaseModel):
    path: str = Field(alias="file_path")
    mode: str = "r"


class _PayloadInput(StringInput):
    """A StringInput subclass is still a payload schema."""


# Reads.


def test_reads_space_separated_keyword_style():
    assert read_field_pairs(
        "path='run_checks.py' offset=0 limit=None", ReadFileInput
    ) == {
        "path": "run_checks.py",
        "offset": "0",
        "limit": None,
    }


@pytest.mark.parametrize(
    ("text", "value"),
    [("path:run_checks.py", "run_checks.py"), ("path:.", "."), ("path:", "")],
)
def test_reads_a_single_colon_pair(text: str, value: str):
    assert read_field_pairs(text, ReadFileInput) == {"path": value}


def test_reads_a_quoted_glob_pattern():
    assert read_field_pairs("pattern='**/*.py'", GrepInput) == {"pattern": "**/*.py"}


@pytest.mark.parametrize(
    "text",
    [
        "pattern='^def add\\\\(' path='' glob='**/*.py'",
        "pattern='^def add\\(' path='' glob='**/*.py'",
    ],
)
def test_quoted_backslash_forms_read_the_same_regex(text: str):
    assert read_field_pairs(text, GrepInput) == {
        "pattern": "^def add\\(",
        "path": "",
        "glob": "**/*.py",
    }


def test_reads_comma_separated_double_quoted_pairs():
    text = 'pattern="Traceback|error", path="", glob="**/*.py", max_matches=100'
    assert read_field_pairs(text, GrepInput) == {
        "pattern": "Traceback|error",
        "path": "",
        "glob": "**/*.py",
        "max_matches": "100",
    }


def test_reads_unquoted_values_with_spaces():
    text = "path=app/c.py old_string=return a new_string=return a + b"
    assert read_field_pairs(text, EditFileInput) == {
        "path": "app/c.py",
        "old_string": "return a",
        "new_string": "return a + b",
    }


def test_reads_a_multi_line_unquoted_value():
    text = (
        "path: app/calculator.py\n"
        "old_string: def add(a, b):\n"
        "    return a\n"
        "new_string: def add(a, b):\n"
        "    return a + b"
    )
    assert read_field_pairs(text, EditFileInput) == {
        "path": "app/calculator.py",
        "old_string": "def add(a, b):\n    return a",
        "new_string": "def add(a, b):\n    return a + b",
    }


def test_an_alias_reads_into_the_field_name_when_the_schema_accepts_names():
    assert read_field_pairs("file_path=x.py mode=w", _AliasInput) == {
        "path": "x.py",
        "mode": "w",
    }
    _AliasInput.model_validate({"path": "x.py", "mode": "w"})


def test_an_alias_stays_the_alias_when_the_schema_validates_by_alias_only():
    read = read_field_pairs("file_path=x.py mode=w", _AliasOnlyInput)
    assert read == {"file_path": "x.py", "mode": "w"}
    assert read is not None
    _AliasOnlyInput.model_validate(read)


def test_reads_a_nested_key_prefix_once():
    assert read_field_pairs("host=host=ok-plc, port=502", _ProbeInput) == {
        "host": "ok-plc",
        "port": "502",
    }


def test_reads_a_comma_inside_a_value_when_every_key_is_declared():
    text = "name=John Doe, notes=hello, world, active=true"
    assert read_field_pairs(text, _PersonInput) == {
        "name": "John Doe",
        "notes": "hello, world",
        "active": "true",
    }


@pytest.mark.parametrize(
    ("text", "schema", "expected"),
    [
        ("pattern=a=b", GrepInput, {"pattern": "a=b"}),
        (
            "url=https://x/?q=1&limit=5",
            _FetchInput,
            {"url": "https://x/?q=1&limit=5"},
        ),
    ],
)
def test_an_equals_sign_inside_a_value_stays_in_the_value(text, schema, expected):
    assert read_field_pairs(text, schema) == expected


def test_two_pairs_read_even_when_a_required_field_is_missing():
    assert read_field_pairs("path='' glob='**/*.py'", GrepInput) == {
        "path": "",
        "glob": "**/*.py",
    }


def test_reads_the_scalar_blob():
    assert read_field_pairs("host=slow-plc, port=502, timeout_s=0.4", _ProbeInput) == {
        "host": "slow-plc",
        "port": "502",
        "timeout_s": "0.4",
    }


def test_reads_dotted_hostnames():
    assert read_field_pairs("host=192.168.1.1, port=502", _ProbeInput) == {
        "host": "192.168.1.1",
        "port": "502",
    }


# Not read.


@pytest.mark.parametrize(
    ("text", "schema"),
    [
        ("ls -la", ShellInput),
        ("FOO=bar ls", ShellInput),
        ("timeout 5 sleep 1", ShellInput),
        ("timeout=5 sleep 1", ShellInput),
        ("command -v python3", ShellInput),
        ("run_checks.py", ReadFileInput),
        ("2+2*3", CalculatorInput),
        ("x = 3", CalculatorInput),
        ("https://example.com", _FetchInput),
        ("see host=ok-plc", _ProbeInput),
        ("host=ok-plc", _ProbeInput),
        ("2+2", _ProbeInput),
        ("PATH=/x", ReadFileInput),
        ("host='ok-plc' api_key=steal port=502", _ProbeInput),
        ("host=ok-plc, port=502, api_key=steal", _ProbeInput),
        ("host=ok-plc, port=502, timeout_s=1, retries=3", _ProbeInput),
        ("pattern=def recursive=true", GrepInput),
        ("command: env FOO=bar ls", ShellInput),
        ("path=a path=b", ReadFileInput),
        ("path='abc", ReadFileInput),
        ("path='x'y", ReadFileInput),
        ("", ReadFileInput),
        ("  ,  ", ReadFileInput),
    ],
)
def test_text_that_is_not_a_field_rendering_is_not_read(text, schema):
    assert read_field_pairs(text, schema) is None


@pytest.mark.parametrize("schema", [StringInput, _PayloadInput])
@pytest.mark.parametrize("text", ["input=hello", "input: hello", "host=a, port=1"])
def test_a_payload_schema_is_never_read(text: str, schema: type[BaseModel]):
    assert read_field_pairs(text, schema) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "old_string: return a\n    total = a + b\nnew_string: return a + b",
            {"old_string": "return a\n    total = a + b", "new_string": "return a + b"},
        ),
        (
            "path=notes.md old_string=see https://x.org new_string=done",
            {
                "path": "notes.md",
                "old_string": "see https://x.org",
                "new_string": "done",
            },
        ),
    ],
)
def test_padded_assignments_and_urls_stay_in_the_value(text, expected):
    assert read_field_pairs(text, EditFileInput) == expected


def test_an_unquoted_value_is_split_before_a_declared_key():
    """The documented limit: an unquoted value ends before <sep><key><SEP>."""
    assert read_field_pairs("command: ls -la | grep timeout=5", ShellInput) == {
        "command": "ls -la | grep",
        "timeout": "5",
    }


@pytest.mark.parametrize(
    "text",
    [
        "path=" + "a " * 32768,
        "path=" + ", " * 32768,
        "path='" + "\\" * 65536,
        "path=" + "path" * 16384,
        "path=x " + "offset" * 10000 + " " + "limit " * 1000,
        "path=" + "p=" * 32768,
    ],
)
def test_adversarial_input_reads_in_linear_time(text: str):
    started = time.perf_counter()
    read_field_pairs(text, ReadFileInput)
    assert time.perf_counter() - started < 1.0


def test_no_value_is_left_with_trailing_separators():
    read: Optional[dict[str, object]] = read_field_pairs(
        "path=x.py ,\n offset=3 ,\n", ReadFileInput
    )
    assert read == {"path": "x.py", "offset": "3"}


def test_an_empty_value_before_the_next_pair_reads_as_empty():
    assert read_field_pairs("path= offset=3 limit=null", ReadFileInput) == {
        "path": "",
        "offset": "3",
        "limit": None,
    }
