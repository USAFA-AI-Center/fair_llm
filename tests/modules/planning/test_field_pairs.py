"""The text planners' reader of field=value and field: value tool_input text."""

from __future__ import annotations

from typing import Optional

import pytest
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.tools import StringInput
from fairlib.modules.action.tools.builtin_tools.edit_file import EditFileInput
from fairlib.modules.action.tools.builtin_tools.grep_tool import GrepInput
from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileInput
from fairlib.modules.action.tools.builtin_tools.safe_calculator import CalculatorInput
from fairlib.modules.action.tools.builtin_tools.shell_tool import ShellInput
from fairlib.modules.action.tools.builtin_tools.write_file import WriteFileInput
from fairlib.modules.planning import kv_repair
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


def test_an_alias_under_name_reading_has_no_field_grammar():
    """A field read under two spellings is refused at registration, so no text reads into it."""
    with pytest.raises(ConfigurationError, match="_AliasInput.path has an alias"):
        read_field_pairs("file_path=x.py mode=w", _AliasInput)


def test_an_alias_stays_the_alias_when_the_schema_validates_by_alias_only():
    read = read_field_pairs("file_path=x.py mode=w", _AliasOnlyInput)
    assert read == {"file_path": "x.py", "mode": "w"}
    assert read is not None
    _AliasOnlyInput.model_validate(read)


class _ValidationAliasInput(BaseModel):
    path: str = Field(validation_alias="file")


class _AliasChoicesInput(BaseModel):
    path: str = Field(validation_alias=AliasChoices("file"))


class _TwoChoicesInput(BaseModel):
    path: str = Field(validation_alias=AliasChoices("file", "filename"))


@pytest.mark.parametrize(
    ("text", "schema", "expected"),
    [
        ("file=x.py", _ValidationAliasInput, {"file": "x.py"}),
        ("file=x.py", _AliasChoicesInput, {"file": "x.py"}),
    ],
)
def test_a_validation_alias_spelling_reads_into_the_wire_key(text, schema, expected):
    read = read_field_pairs(text, schema)
    assert read == expected
    assert schema.model_validate(read).path == "x.py"


def test_a_second_alias_choice_is_refused_with_its_schema():
    assert read_field_pairs("filename=x.py", _AliasChoicesInput) is None
    with pytest.raises(ConfigurationError, match="several spellings"):
        read_field_pairs("filename=x.py", _TwoChoicesInput)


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


class _NameNotesInput(BaseModel):
    name: str
    notes: str


def test_a_comma_inside_a_value_is_not_read_when_a_key_is_undeclared():
    text = "name=John Doe, notes=hello, world, active=true"
    assert read_field_pairs(text, _NameNotesInput) is None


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
def test_adversarial_input_reads_in_linear_time(text: str, monkeypatch):
    """Each position is looked at for a pair head at most once, so the work is linear."""
    calls = 0
    real_head = kv_repair.field_pair_head

    def counting_head(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_head(*args, **kwargs)

    monkeypatch.setattr(kv_repair, "field_pair_head", counting_head)
    read_field_pairs(text, ReadFileInput)
    assert 0 < calls <= len(text)


def test_a_one_line_comma_run_separates_pairs_and_trailing_whitespace_is_dropped():
    read: Optional[dict[str, object]] = read_field_pairs(
        "path=x.py , offset=3 \n", ReadFileInput
    )
    assert read == {"path": "x.py", "offset": "3"}


@pytest.mark.parametrize(
    ("text", "schema", "expected"),
    [
        ("command: echo a,", ShellInput, {"command": "echo a,"}),
        (
            "path: a.csv content: a,b,",
            WriteFileInput,
            {"path": "a.csv", "content": "a,b,"},
        ),
        (
            "path: a.py\ncontent: x = [1,\n    2,",
            WriteFileInput,
            {"path": "a.py", "content": "x = [1,\n    2,"},
        ),
        ("path=x.py offset=3 ,", ReadFileInput, {"path": "x.py", "offset": "3 ,"}),
    ],
)
def test_a_comma_ending_the_last_value_is_part_of_it(text: str, schema, expected):
    assert read_field_pairs(text, schema) == expected


@pytest.mark.parametrize(
    "text",
    [
        "path: m.py\nold_string: x = [1, 2,\nnew_string: x = [1, 2",
        "path: m.py ,\nold_string: a\nnew_string: b",
        "path: m.py\n,\nold_string: a\nnew_string: b",
    ],
)
def test_a_comma_and_a_line_break_before_a_field_line_are_not_read(text: str):
    assert read_field_pairs(text, EditFileInput) is None


def test_an_empty_value_before_the_next_pair_reads_as_empty():
    assert read_field_pairs("path= offset=3 limit=null", ReadFileInput) == {
        "path": "",
        "offset": "3",
        "limit": None,
    }


@pytest.mark.parametrize(
    "text",
    [
        "path: a.py\nold_string: x\nnew_string: import os\ndef main():\n    pass",
        "path: a.py\nold_string: x\nnew_string: done\n\nThis fixes the bug.",
        "path: a.py\nold_string: x\nnew_string:\nfirst line\nsecond line",
    ],
)
def test_an_unquoted_value_running_onto_a_column_zero_line_is_not_read(text: str):
    assert read_field_pairs(text, EditFileInput) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "path: a.py\nold_string: x\nnew_string: def f():\n    return 1\n\n    # end",
            {
                "path": "a.py",
                "old_string": "x",
                "new_string": "def f():\n    return 1\n\n    # end",
            },
        ),
        (
            "path: a.py\r\nold_string: x\r\nnew_string: a\r\n\tb\r\n",
            {"path": "a.py", "old_string": "x", "new_string": "a\r\n\tb"},
        ),
        (
            'path: a.py\nold_string: x\nnew_string: "import os\ndef main():\n    pass"',
            {
                "path": "a.py",
                "old_string": "x",
                "new_string": "import os\ndef main():\n    pass",
            },
        ),
    ],
)
def test_indented_blank_and_quoted_continuations_are_read(text: str, expected):
    assert read_field_pairs(text, EditFileInput) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("path:\nrun.py offset=0", {"path": "run.py", "offset": "0"}),
        ("path:\n'run.py'\noffset:\n0", {"path": "run.py", "offset": "0"}),
    ],
)
def test_a_value_on_the_line_after_its_key_is_read(text: str, expected):
    assert read_field_pairs(text, ReadFileInput) == expected


def test_a_blank_line_between_a_key_and_prose_is_not_read_as_the_value():
    text = "path: a.py\nold_string: x\nnew_string:\n\nThis fixes the bug."
    assert read_field_pairs(text, EditFileInput) is None


@pytest.mark.parametrize(
    "tail",
    [
        "new_string:\n\n    return 1",
        'new_string:\n\n    "y"',
        "new_string:\n  \n  return 1",
        "new_string:\r\n\r\n    return 1",
    ],
)
def test_an_indented_value_after_a_blank_line_is_not_read(tail: str):
    assert read_field_pairs(f"path: a.py\nold_string: x\n{tail}", EditFileInput) is None


class _CodeInput(BaseModel):
    code: str


def test_a_quoted_value_after_a_blank_line_is_not_read():
    assert read_field_pairs("code:\n\n  'x'", _CodeInput) is None


def test_a_comma_line_at_column_zero_declines_and_an_indented_one_is_read():
    assert read_field_pairs("code: a\n,\n  b", _CodeInput) is None
    assert read_field_pairs("code: a\n  ,\n  b", _CodeInput) == {"code": "a\n  ,\n  b"}


class _NoteInput(BaseModel):
    text: str
    count: int = 1


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "text=meeting at 10:30 tomorrow count=2",
            {"text": "meeting at 10:30 tomorrow", "count": "2"},
        ),
        ("text=solve 2x=4 count=2", {"text": "solve 2x=4", "count": "2"}),
    ],
)
def test_a_digit_led_word_and_sign_inside_a_value_is_not_a_field(text, expected):
    assert read_field_pairs(text, _NoteInput) == expected


@pytest.mark.parametrize("text", ["path:\n  'a.py'", 'path:\r\n\t"a.py"'])
def test_an_indented_quoted_value_on_the_next_line_is_read(text: str):
    assert read_field_pairs(text, ReadFileInput) == {"path": "a.py"}


@pytest.mark.parametrize(
    "text",
    [
        "  command: ls\n  Then I will read the listing.",
        "path: a.txt\n  content: hello\n  I have written the file.",
        "    path: a.py\n    content: x = 1\n    Done.",
        "path: a.txt\n\tcontent: hello\n\tDone.",
    ],
)
def test_a_line_not_indented_past_its_keys_line_ends_the_read(text: str):
    schema = ShellInput if text.lstrip().startswith("command") else WriteFileInput
    assert read_field_pairs(text, schema) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "path: a.txt\n  content: line one\n    line two",
            {"path": "a.txt", "content": "line one\n    line two"},
        ),
        (
            "  path: a.txt\n  content: line one\n     line two",
            {"path": "a.txt", "content": "line one\n     line two"},
        ),
    ],
)
def test_a_line_indented_past_its_keys_line_continues_the_value(text, expected):
    assert read_field_pairs(text, WriteFileInput) == expected


@pytest.mark.parametrize(
    ("text", "schema"),
    [(", path: a.py content: hi", WriteFileInput), (",\ncommand: ls", ShellInput)],
)
def test_text_that_opens_with_a_separator_is_not_read(text, schema):
    assert read_field_pairs(text, schema) is None


def test_a_field_name_the_schema_validates_only_by_alias_is_not_read():
    assert read_field_pairs("path=x.py mode=w", _AliasOnlyInput) is None
    read = read_field_pairs("file_path=x.py mode=w", _AliasOnlyInput)
    assert read is not None
    _AliasOnlyInput.model_validate(read)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "path:\n  out.py\ncontent:\n  print(1)",
            {"path": "out.py", "content": "print(1)"},
        ),
        (
            "path: a.py\ncontent:\n    print(1)\n    print(2)\n      nested",
            {"path": "a.py", "content": "print(1)\nprint(2)\n  nested"},
        ),
        ("path:\n\tnotes.txt", {"path": "notes.txt"}),
    ],
)
def test_the_indent_of_a_value_on_the_line_after_its_key_is_layout(text, expected):
    assert (
        read_field_pairs(text, WriteFileInput if "content" in text else ReadFileInput)
        == expected
    )


@pytest.mark.parametrize(
    "text",
    [
        "path: a.py\ncontent:\n    first\n  second",
        "path: a.py\ncontent: |\n  line one",
        "path: a.py\ncontent: >-\n  line one",
        "path: a.py\ncontent: |",
    ],
)
def test_a_broken_layout_or_a_yaml_block_indicator_is_not_read(text):
    assert read_field_pairs(text, WriteFileInput) is None


class _DashedInput(BaseModel):
    file_path: str = Field(alias="file-path")


class _PrefixedInput(BaseModel):
    path: str
    path_glob: str = "*"


def test_a_declared_key_that_is_not_an_identifier_is_read():
    assert read_field_pairs("file-path: a.txt", _DashedInput) == {"file-path": "a.txt"}


def test_the_longest_declared_key_at_a_position_is_read():
    assert read_field_pairs("path: src path_glob: *.py", _PrefixedInput) == {
        "path": "src",
        "path_glob": "*.py",
    }


def test_a_quoted_value_run_into_the_next_key_is_not_read():
    assert read_field_pairs('pattern: "abc"path: src', GrepInput) is None


def test_a_blank_line_inside_a_laid_out_value_is_kept():
    assert read_field_pairs("path: a.py\ncontent:\n  a\n\n  b", WriteFileInput) == {
        "path": "a.py",
        "content": "a\n\nb",
    }
