# tests/modules/action/tools/builtin_tools/test_standard_file_tools.py
"""Tests for the read-only standard file tools (task 6b).

Covers the shared confinement guarantee and each tool's behavior, driven
through the typed contract: a validated input model in, a ToolOutput out, a
ToolInvocationError on failure.
"""

import inspect
import os
import re
import sys
from pathlib import Path
from typing import List, Tuple

import pytest

from fairlib.core.bounded_request import bounded_tool_request
from fairlib.core.errors import (
    ConfigurationError,
    ToolInputValidationError,
    ToolInvocationError,
)
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.sandbox import IsolationLevel, is_json_value
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import SideEffect, StringInput, ToolOutput
from fairlib.modules.action.tools.advanced_calculus_tool import AdvancedCalculusTool
from fairlib.modules.action.tools.builtin_tools.edit_file import EditFileTool
from fairlib.modules.action.tools.builtin_tools.glob_tool import (
    GlobInput,
    GlobMatches,
    GlobTool,
)
from fairlib.modules.action.tools.builtin_tools.grep_tool import (
    GrepInput,
    GrepResult,
    GrepTool,
)
from fairlib.modules.action.tools.builtin_tools.list_dir import (
    DirListing,
    ListDirInput,
    ListDirTool,
)
from fairlib.modules.action.tools.builtin_tools.read_file import (
    FileContent,
    ReadFileInput,
    ReadFileTool,
)
from fairlib.modules.action.tools.builtin_tools.replace_file import (
    ReplaceFileInput,
    ReplaceFileTool,
)
from fairlib.modules.action.tools.builtin_tools.shell_tool import ShellTool
from fairlib.modules.action.tools.builtin_tools.simple_calculator import (
    SimpleCalculatorTool,
)
from fairlib.modules.action.tools.builtin_tools.write_file import WriteFileTool
from fairlib.modules.action.tools.code_execution_tool import CodeExecutionTool
from fairlib.modules.action.tools.grading_tool import (
    GradeCodeFromRubricTool,
    GradeEssayFromRubricTool,
)
from fairlib.modules.action.tools.rag_tool import RAGQueryTool
from fairlib.modules.action.tools.run_python_tool import RunPythonTool
from tests.dispatching import dispatch_one
from tests.tool_context import call_context


@pytest.fixture
def tree(tmp_path):
    """A small fixture tree under a confinement root.

    root/
      readme.md
      src/
        alpha.py   (contains "def target")
        beta.py
      data/
        notes.txt
        blob.bin   (binary)
    """
    (tmp_path / "readme.md").write_text("# Title\nline two\nline three\n")
    src = tmp_path / "src"
    src.mkdir()
    (src / "alpha.py").write_text("import os\n\ndef target():\n    return 1\n")
    (src / "beta.py").write_text("x = 2\n# TARGET in a comment\n")
    data = tmp_path / "data"
    data.mkdir()
    (data / "notes.txt").write_text("first\nsecond\nthird\n")
    (data / "blob.bin").write_bytes(b"\x00\x01\x02binary\x00")
    return tmp_path


# Confinement -------------------------------------------------------------


def test_missing_root_is_configuration_error():
    with pytest.raises(ConfigurationError):
        ReadFileTool(None)


def test_nonexistent_root_is_configuration_error(tmp_path):
    with pytest.raises(ConfigurationError):
        GrepTool(tmp_path / "does_not_exist")


def test_file_as_root_is_configuration_error(tree):
    with pytest.raises(ConfigurationError):
        ListDirTool(tree / "readme.md")


@pytest.mark.parametrize("as_path", [False, True])
def test_a_root_holding_a_nul_byte_is_configuration_error(tmp_path, as_path):
    root = f"{tmp_path}/\0x"
    with pytest.raises(ConfigurationError, match="NUL"):
        ReadFileTool(Path(root) if as_path else root)


@pytest.mark.asyncio
async def test_parent_traversal_rejected(tree):
    tool = ReadFileTool(tree / "src")
    with pytest.raises(ToolInvocationError):
        await tool.acall(ReadFileInput(path="../readme.md"), call_context(tool))


@pytest.mark.asyncio
async def test_absolute_path_rejected(tree):
    tool = ReadFileTool(tree)
    with pytest.raises(ToolInvocationError):
        await tool.acall(ReadFileInput(path="/etc/passwd"), call_context(tool))


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink semantics")
async def test_symlink_escaping_root_rejected(tree, tmp_path):
    outside = tmp_path.parent / "outside_secret.txt"
    outside.write_text("secret\n")
    link = tree / "escape.txt"
    try:
        os.symlink(outside, link)
    except OSError:
        pytest.skip("symlinks not permitted in this environment")
    tool = ReadFileTool(tree)
    with pytest.raises(ToolInvocationError):
        await tool.acall(ReadFileInput(path="escape.txt"), call_context(tool))


# Contract attributes -----------------------------------------------------


@pytest.mark.parametrize("cls", [ReadFileTool, ListDirTool, GlobTool, GrepTool])
def test_tools_declare_readonly_contract(cls, tree):
    tool = cls(tree)
    assert tool.side_effect is SideEffect.READ_ONLY
    assert tool.required_capability == "filesystem.read"
    assert tool.name
    assert issubclass(tool.output_schema, ToolOutput)


# read_file ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_read_file_basic(tree):
    out = await ReadFileTool(tree).acall(
        ReadFileInput(path="readme.md"), call_context(ReadFileTool(tree))
    )
    assert isinstance(out, FileContent)
    assert out.content == "# Title\nline two\nline three"
    assert out.total_lines == 3
    assert out.truncated is False
    assert "readme.md" in out.render()


@pytest.mark.asyncio
async def test_read_file_window(tree):
    out = await ReadFileTool(tree).acall(
        ReadFileInput(path="readme.md", start_line=2, limit=1),
        call_context(ReadFileTool(tree)),
    )
    assert isinstance(out, FileContent)
    assert out.content == "line two"
    assert out.start_line == 2
    assert out.returned_lines == 1
    assert out.truncated is True  # lines remain after the window
    assert out.render().startswith("readme.md (lines 2-2 of 3, ")


@pytest.mark.asyncio
async def test_read_file_start_line_one_is_the_first_line(tree):
    out = await ReadFileTool(tree).acall(
        ReadFileInput(path="readme.md", start_line=1), call_context(ReadFileTool(tree))
    )
    assert isinstance(out, FileContent)
    assert out.content == "# Title\nline two\nline three"
    assert out.start_line == 1
    assert out.render().startswith("readme.md (lines 1-3 of 3, ")
    assert ReadFileInput(path="readme.md").start_line == 1


@pytest.mark.asyncio
async def test_read_file_start_line_past_the_end_states_the_line_count(tree):
    with pytest.raises(ToolInvocationError) as caught:
        await ReadFileTool(tree).acall(
            ReadFileInput(path="readme.md", start_line=4),
            call_context(ReadFileTool(tree)),
        )
    assert str(caught.value) == (
        "start_line 4 is past the end of 'readme.md', which has 3 lines."
    )


@pytest.mark.asyncio
async def test_read_file_start_line_past_the_byte_cap_states_the_lines_read(tree):
    (tree / "big.txt").write_text("\n".join(f"line {i}" for i in range(1000)))
    with pytest.raises(ToolInvocationError) as caught:
        await ReadFileTool(tree, max_bytes=50).acall(
            ReadFileInput(path="big.txt", start_line=900),
            call_context(ReadFileTool(tree, max_bytes=50)),
        )
    assert str(caught.value) == (
        "start_line 900 is past the 8 lines of 'big.txt' that its first 50 bytes "
        "hold, all that this tool reads."
    )


@pytest.mark.asyncio
async def test_read_file_start_line_one_of_an_empty_file_reads_no_lines(tree):
    (tree / "empty.txt").write_text("")
    out = await ReadFileTool(tree).acall(
        ReadFileInput(path="empty.txt"), call_context(ReadFileTool(tree))
    )
    assert isinstance(out, FileContent)
    assert out.content == ""
    assert out.returned_lines == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_input",
    [
        {"path": "readme.md", "start_line": 0},
        {"path": "readme.md", "start_line": -1},
        {"path": "readme.md", "offset": 1},
    ],
    ids=["zero", "negative", "offset"],
)
async def test_read_file_refuses_a_start_line_below_one_and_an_offset(tree, tool_input):
    registry = ToolRegistry()
    registry.register_tool(ReadFileTool(tree))
    with pytest.raises(ToolInputValidationError):
        await dispatch_one(ToolExecutor(registry), "read_file", tool_input)


@pytest.mark.asyncio
async def test_read_file_binary_refused(tree):
    with pytest.raises(ToolInvocationError):
        await ReadFileTool(tree).acall(
            ReadFileInput(path="data/blob.bin"), call_context(ReadFileTool(tree))
        )


@pytest.mark.asyncio
async def test_read_file_missing(tree):
    with pytest.raises(ToolInvocationError):
        await ReadFileTool(tree).acall(
            ReadFileInput(path="nope.md"), call_context(ReadFileTool(tree))
        )


@pytest.mark.asyncio
async def test_read_file_on_directory_errors(tree):
    with pytest.raises(ToolInvocationError):
        await ReadFileTool(tree).acall(
            ReadFileInput(path="src"), call_context(ReadFileTool(tree))
        )


@pytest.mark.asyncio
async def test_read_file_byte_cap_truncates(tree):
    big = tree / "big.txt"
    big.write_text("\n".join(f"line {i}" for i in range(1000)))
    out = await ReadFileTool(tree, max_bytes=50).acall(
        ReadFileInput(path="big.txt"), call_context(ReadFileTool(tree, max_bytes=50))
    )
    assert isinstance(out, FileContent)
    assert out.truncated is True
    assert out.size_bytes > 50


# list_dir ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_list_dir_root_and_signals(tree):
    out = await ListDirTool(tree).acall(ListDirInput(), call_context(ListDirTool(tree)))
    assert isinstance(out, DirListing)
    names = [e.name for e in out.entries]
    assert {"readme.md", "src", "data"} <= set(names)
    # Directories sort before files.
    assert out.entries[0].is_dir is True
    # Every entry carries the disclosure signals.
    for entry in out.entries:
        assert entry.size_bytes >= 0
        assert entry.modified > 0


@pytest.mark.asyncio
async def test_list_dir_not_a_directory(tree):
    with pytest.raises(ToolInvocationError):
        await ListDirTool(tree).acall(
            ListDirInput(path="readme.md"), call_context(ListDirTool(tree))
        )


# glob --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_glob_recursive_python_files(tree):
    out = await GlobTool(tree).acall(
        GlobInput(pattern="**/*.py"), call_context(GlobTool(tree))
    )
    assert isinstance(out, GlobMatches)
    paths = {m.path for m in out.matches}
    assert paths == {"src/alpha.py", "src/beta.py"}


@pytest.mark.asyncio
async def test_glob_sorted_newest_first(tree):
    # Make beta newer than alpha; it must come first.
    alpha = tree / "src" / "alpha.py"
    beta = tree / "src" / "beta.py"
    os.utime(alpha, (1_000_000, 1_000_000))
    os.utime(beta, (2_000_000, 2_000_000))
    out = await GlobTool(tree).acall(
        GlobInput(pattern="src/*.py"), call_context(GlobTool(tree))
    )
    assert isinstance(out, GlobMatches)
    assert [m.path for m in out.matches] == ["src/beta.py", "src/alpha.py"]


@pytest.mark.asyncio
async def test_glob_limit_truncates(tree):
    out = await GlobTool(tree).acall(
        GlobInput(pattern="**/*.py", limit=1), call_context(GlobTool(tree))
    )
    assert isinstance(out, GlobMatches)
    assert len(out.matches) == 1
    assert out.truncated is True


@pytest.mark.asyncio
async def test_glob_absolute_pattern_rejected(tree):
    # The input schema refuses an absolute glob; the tool refuses one that
    # reaches it without validation too.
    with pytest.raises(ValueError, match="relative to the tool's root"):
        GlobInput(pattern="/etc/*")
    with pytest.raises(ToolInvocationError):
        await GlobTool(tree).acall(
            GlobInput.model_construct(pattern="/etc/*", limit=100),
            call_context(GlobTool(tree)),
        )


@pytest.mark.asyncio
async def test_glob_no_matches(tree):
    out = await GlobTool(tree).acall(
        GlobInput(pattern="**/*.rs"), call_context(GlobTool(tree))
    )
    assert isinstance(out, GlobMatches)
    assert out.matches == []
    assert "No matches" in out.render()


# grep --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_grep_finds_matches_with_summary(tree):
    out = await GrepTool(tree).acall(
        GrepInput(pattern=r"def target"), call_context(GrepTool(tree))
    )
    assert isinstance(out, GrepResult)
    assert out.matches[0].path == "src/alpha.py"
    assert out.matches[0].line_number == 3
    assert out.file_summaries[0].match_count == 1
    assert out.files_searched == [
        "data/blob.bin",
        "data/notes.txt",
        "readme.md",
        "src/alpha.py",
        "src/beta.py",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "separator",
    ["\r", "\r\n", "\x0c", "\x1c", "\u2028"],
    ids=["return", "return-newline", "form-feed", "file-separator", "line-separator"],
)
async def test_grep_numbers_lines_as_read_file_does(tree, separator):
    """A grep match's line number is the start_line read_file reads it at."""
    (tree / "sep.txt").write_bytes(
        f"one{separator}two\nthree\x0cfour\nfive\n".encode("utf-8")
    )
    out = await GrepTool(tree).acall(
        GrepInput(pattern="t|f", path="sep.txt"), call_context(GrepTool(tree))
    )
    assert isinstance(out, GrepResult)
    assert [(m.line_number, m.line) for m in out.matches] == [
        (2, "two"),
        (3, "three"),
        (4, "four"),
        (5, "five"),
    ]
    for match in out.matches:
        read = await ReadFileTool(tree).acall(
            ReadFileInput(path="sep.txt", start_line=match.line_number, limit=1),
            call_context(ReadFileTool(tree)),
        )
        assert isinstance(read, FileContent)
        assert read.content == match.line


@pytest.mark.asyncio
async def test_grep_ignore_case(tree):
    sensitive = await GrepTool(tree).acall(
        GrepInput(pattern="target"), call_context(GrepTool(tree))
    )
    assert isinstance(sensitive, GrepResult)
    insensitive = await GrepTool(tree).acall(
        GrepInput(pattern="target", ignore_case=True), call_context(GrepTool(tree))
    )
    assert isinstance(insensitive, GrepResult)
    # Case-insensitive also catches "TARGET" in beta.py's comment.
    assert len(insensitive.matches) > len(sensitive.matches)


@pytest.mark.asyncio
async def test_grep_glob_filter_scopes_files(tree):
    (tree / "top.txt").write_text("hi\n")
    out = await GrepTool(tree).acall(
        GrepInput(pattern="i", glob="*.txt"), call_context(GrepTool(tree))
    )
    assert isinstance(out, GrepResult)
    assert all(m.path.endswith(".txt") for m in out.matches)
    # The glob matches at any depth: a file directly in the root and one below it.
    assert {"data/notes.txt", "top.txt"} <= set(out.files_searched)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path, glob, text",
    [
        (
            "",
            "*.md,README*",
            "No file matched the glob '*.md,README*', so no file was searched for /zzz/.",
        ),
        ("empty", None, "No file was searched for /zzz/."),
        (
            "",
            "*/*",
            "No matches for /zzz/ in the 4 file(s) searched: data/blob.bin, "
            "data/notes.txt, src/alpha.py, src/beta.py.",
        ),
    ],
    ids=["comma-glob", "empty-folder", "skips-top-level"],
)
async def test_grep_no_match_says_which_files_it_searched(tree, path, glob, text):
    (tree / "empty").mkdir()
    out = await GrepTool(tree).acall(
        GrepInput(pattern="zzz", path=path, glob=glob), call_context(GrepTool(tree))
    )
    assert out.render() == text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "count, ending", [(20, ", f19.txt."), (23, ", f19.txt, and 3 more.")]
)
async def test_grep_no_match_names_at_most_twenty_files(tmp_path, count, ending):
    for i in range(count):
        (tmp_path / f"f{i:02}.txt").write_text("text\n")
    out = await GrepTool(tmp_path).acall(
        GrepInput(pattern="zzz"), call_context(GrepTool(tmp_path))
    )
    assert isinstance(out, GrepResult)
    assert out.files_searched == [f"f{i:02}.txt" for i in range(min(count, 20))]
    assert out.searched_count == count
    assert out.render().endswith(ending)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_glob", ["**/*.md,**/*.txt", "src**/*.py"])
async def test_grep_invalid_glob_is_a_typed_error_naming_a_valid_glob(tree, bad_glob):
    """A glob pathlib refuses is a ToolInvocationError saying what a glob is."""
    with pytest.raises(ToolInvocationError) as caught:
        await GrepTool(tree).acall(
            GrepInput(pattern="def", glob=bad_glob), call_context(GrepTool(tree))
        )
    message = str(caught.value)
    assert caught.value.tool_name == "grep"
    assert f"Invalid glob '{bad_glob}'" in message
    assert "one pattern per call" in message
    assert "'**' stands alone" in message


@pytest.mark.asyncio
async def test_glob_invalid_pattern_names_a_valid_glob(tree):
    """The glob tool refuses the same way, with the same explanation."""
    with pytest.raises(ToolInvocationError) as caught:
        await GlobTool(tree).acall(
            GlobInput(pattern="**/*.md,**/*.txt"), call_context(GlobTool(tree))
        )
    assert caught.value.tool_name == "glob"
    assert "Invalid glob '**/*.md,**/*.txt'" in str(caught.value)
    assert "one pattern per call" in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_glob", ["**/*.md,**/*.txt", "src**/*.py", "a/b**"])
async def test_a_partial_double_star_is_refused_whatever_pathlib_accepts(
    tree, bad_glob, monkeypatch
):
    """The '**' rule is the tools' own: a pathlib that accepts the glob changes nothing."""

    def _accepting(self, pattern, *args, **kwargs):
        return iter(())

    monkeypatch.setattr(Path, "glob", _accepting)
    monkeypatch.setattr(Path, "rglob", _accepting)
    pairs: List[Tuple[AbstractTool, object]] = [
        (GlobTool(tree), GlobInput(pattern=bad_glob)),
        (GrepTool(tree), GrepInput(pattern="def", glob=bad_glob)),
    ]
    for tool, request in pairs:
        with pytest.raises(ToolInvocationError) as caught:
            await tool.acall(request, call_context(tool))
        assert f"Invalid glob '{bad_glob}'" in str(caught.value)
        assert caught.value.raw_output == "'**' can only be an entire path component"


@pytest.mark.asyncio
async def test_grep_path_scopes_search(tree):
    out = await GrepTool(tree).acall(
        GrepInput(pattern="second", path="data"), call_context(GrepTool(tree))
    )
    assert isinstance(out, GrepResult)
    assert all(m.path.startswith("data/") for m in out.matches)


@pytest.mark.asyncio
async def test_grep_skips_binary(tree):
    out = await GrepTool(tree).acall(
        GrepInput(pattern="binary"), call_context(GrepTool(tree))
    )
    assert isinstance(out, GrepResult)
    # blob.bin contains the bytes "binary" but is binary and must be skipped.
    assert all(not m.path.endswith(".bin") for m in out.matches)


@pytest.mark.asyncio
async def test_grep_invalid_regex(tree):
    with pytest.raises(ToolInvocationError):
        await GrepTool(tree).acall(GrepInput(pattern="("), call_context(GrepTool(tree)))


@pytest.mark.asyncio
async def test_grep_max_matches_truncates(tree):
    out = await GrepTool(tree).acall(
        GrepInput(pattern=".", max_matches=2), call_context(GrepTool(tree))
    )
    assert isinstance(out, GrepResult)
    assert len(out.matches) == 2
    assert out.truncated is True
    assert out.files_searched == ["data/blob.bin", "data/notes.txt"]
    assert out.searched_count == 2


@pytest.mark.asyncio
async def test_read_file_byte_cap_reads_settings(tree, restore_settings_singleton):
    import fairlib.core.config as config_mod

    config_mod.settings.limits.files.max_read_bytes = 7
    out = await ReadFileTool(tree).acall(
        ReadFileInput(path="readme.md"), call_context(ReadFileTool(tree))
    )
    assert isinstance(out, FileContent)
    assert out.content == "# Title"
    assert out.truncated is True
    assert out.size_bytes > 7


# Rebuilding in a bounded child

_ROOTED_TOOLS = [
    ReadFileTool,
    GlobTool,
    GrepTool,
    ListDirTool,
    WriteFileTool,
    EditFileTool,
    ReplaceFileTool,
]


@pytest.mark.parametrize("cls", _ROOTED_TOOLS)
def test_every_rooted_tool_round_trips_through_its_construction(cls, tree):
    tool = cls(tree)
    construction = tool.bounded_construction()
    assert is_json_value(dict(construction))
    assert construction["root"] == str(tree.resolve())
    rebuilt = cls(**construction)
    assert rebuilt.root == tool.root
    assert rebuilt.bounded_construction() == construction


@pytest.mark.parametrize("cls", _ROOTED_TOOLS)
def test_every_rooted_tool_passes_the_bounded_request_checks(cls, tree):
    request = bounded_tool_request(
        cls(tree), StringInput(input="x"), call_context(cls(tree))
    )
    assert request["construction"] == cls(tree).bounded_construction()


@pytest.mark.parametrize(
    "cls", [ReadFileTool, WriteFileTool, EditFileTool, ReplaceFileTool]
)
def test_an_explicit_byte_cap_travels(cls, tree):
    assert cls(tree, max_bytes=50).bounded_construction() == {
        "root": str(tree.resolve()),
        "max_bytes": 50,
    }


@pytest.mark.parametrize("cls", [GlobTool, GrepTool, ListDirTool])
def test_a_tool_without_further_parameters_carries_its_root_alone(cls, tree):
    assert cls(tree).bounded_construction() == {"root": str(tree.resolve())}


@pytest.mark.parametrize(
    ("cls", "setting"),
    [
        (ReadFileTool, "max_read_bytes"),
        (WriteFileTool, "max_write_bytes"),
        (EditFileTool, "max_write_bytes"),
        (ReplaceFileTool, "max_write_bytes"),
    ],
)
def test_the_byte_cap_is_resolved_in_the_parent_not_again_in_the_child(
    cls, setting, tree, monkeypatch
):
    import fairlib.core.config as config_mod

    monkeypatch.setattr(config_mod.settings.limits.files, setting, 123)
    construction = cls(tree).bounded_construction()
    assert construction["max_bytes"] == 123
    monkeypatch.setattr(config_mod.settings.limits.files, setting, 999)
    assert cls(**construction).bounded_construction()["max_bytes"] == 123


# Path and pattern validation.


def _rooted_tools(tree: Path) -> dict:
    from fairlib.modules.action.tools.builtin_tools.edit_file import EditFileTool
    from fairlib.modules.action.tools.builtin_tools.write_file import WriteFileTool

    return {
        "read_file": (ReadFileTool(tree), {"path": "a\0b"}),
        "list_dir": (ListDirTool(tree), {"path": "a\0b"}),
        "glob": (GlobTool(tree), {"pattern": "a\0*"}),
        "grep": (GrepTool(tree), {"pattern": "x", "path": "a\0b"}),
        "write_file": (WriteFileTool(tree), {"path": "a\0b", "content": "x"}),
        "edit_file": (
            EditFileTool(tree),
            {"path": "a\0b", "old_string": "x", "new_string": "y"},
        ),
        "replace_file": (ReplaceFileTool(tree), {"path": "a\0b", "content": "x"}),
    }


def _executor_for(tool):
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.core.tool_registry import ToolRegistry

    registry = ToolRegistry()
    registry.register_tool(tool)
    return ToolExecutor(registry)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name", ["read_file", "list_dir", "glob", "grep", "write_file", "edit_file"]
)
async def test_a_nul_byte_in_a_path_is_refused_typed_by_every_rooted_tool(
    tree, name, monkeypatch
):
    from fairlib.core.errors import ToolInputValidationError

    tool, tool_input = _rooted_tools(tree)[name]

    async def never(*args, **kwargs):
        raise AssertionError("the tool ran on a path holding a NUL byte")

    monkeypatch.setattr(tool, "acall", never)
    with pytest.raises(ToolInputValidationError) as caught:
        await dispatch_one(_executor_for(tool), name, tool_input)
    assert "NUL" in str(caught.value)
    assert caught.value.schema_hint


@pytest.mark.asyncio
@pytest.mark.parametrize("pattern", ["../*", "/etc/*", "sub/../../*"])
@pytest.mark.parametrize("name", ["glob", "grep"])
async def test_a_parent_or_absolute_pattern_is_refused_before_any_filesystem_read(
    tree, name, pattern, monkeypatch
):
    from fairlib.core.errors import ToolInputValidationError

    walked = []
    for method in ("glob", "rglob", "iterdir", "exists", "resolve"):
        original = getattr(Path, method)

        def recording(self, *args, _original=original, _method=method, **kwargs):
            walked.append(_method)
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(Path, method, recording)
    tool = GlobTool(tree) if name == "glob" else GrepTool(tree)
    tool_input = (
        {"pattern": pattern} if name == "glob" else {"pattern": "x", "glob": pattern}
    )
    executor = _executor_for(tool)
    walked.clear()
    with pytest.raises(ToolInputValidationError) as caught:
        await dispatch_one(executor, name, tool_input)
    assert "relative to the tool's root" in str(caught.value)
    assert walked == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name, tool_input",
    [
        ("read_file", {"path": "ROOT/in.txt"}),
        ("list_dir", {"path": "ROOT/sub"}),
        ("grep", {"pattern": "x", "path": "ROOT/sub"}),
        ("edit_file", {"path": "ROOT/in.txt", "old_string": "x", "new_string": "y"}),
        ("replace_file", {"path": "ROOT/in.txt", "content": "y"}),
    ],
)
async def test_a_missing_path_names_where_it_was_looked_for(tmp_path, name, tool_input):
    from fairlib.modules.action.tools.builtin_tools.edit_file import EditFileTool

    root = tmp_path / "proj"
    root.mkdir()
    (root / "in.txt").write_text("x\n")
    (root / "sub").mkdir()
    tools = {
        "read_file": ReadFileTool,
        "list_dir": ListDirTool,
        "grep": GrepTool,
        "edit_file": EditFileTool,
        "replace_file": ReplaceFileTool,
    }
    tool = tools[name](root)
    given = {
        key: value.replace("ROOT", "proj") if isinstance(value, str) else value
        for key, value in tool_input.items()
    }
    with pytest.raises(ToolInvocationError) as caught:
        await dispatch_one(_executor_for(tool), name, given)
    message = str(caught.value)
    assert "does not exist" in message
    assert "relative to the tool's root directory 'proj'" in message
    assert str(tmp_path) not in message


class _HostileText(OSError):
    """An OSError whose message is far longer than any bound."""

    def __str__(self) -> str:
        return "x" * 100_000


class _HostileRegexError(re.error):
    def __str__(self) -> str:
        return "x" * 100_000


class _HostileArithmetic(ZeroDivisionError):
    def __str__(self) -> str:
        return "x" * 100_000


def _raise(error):
    def raiser(*args, **kwargs):
        raise error

    return raiser


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "site",
    [
        "read_file",
        "edit_file_read",
        "edit_file_write",
        "replace_file_read",
        "replace_file_write",
        "write_file",
        "grep",
        "simple_calculator",
    ],
)
async def test_raw_output_is_bounded_exception_text(tree, site, monkeypatch):
    from types import SimpleNamespace

    from fairlib.core.limits import exception_text
    from fairlib.modules.action.tools.builtin_tools import grep_tool
    from fairlib.modules.action.tools.builtin_tools.edit_file import (
        EditFileInput,
        EditFileTool,
    )
    from fairlib.modules.action.tools.builtin_tools.simple_calculator import (
        CalculatorInput,
        SimpleCalculatorTool,
    )
    from fairlib.modules.action.tools.builtin_tools.write_file import (
        WriteFileInput,
        WriteFileTool,
    )

    error = _HostileText()
    if site == "read_file":
        monkeypatch.setattr(Path, "open", _raise(error))
        call = ReadFileTool(tree).acall(
            ReadFileInput(path="readme.md"), call_context(ReadFileTool(tree))
        )
    elif site == "edit_file_read":
        monkeypatch.setattr(Path, "read_bytes", _raise(error))
        call = EditFileTool(tree).acall(
            EditFileInput(path="readme.md", old_string="Title", new_string="T"),
            call_context(EditFileTool(tree)),
        )
    elif site == "edit_file_write":
        monkeypatch.setattr(Path, "write_bytes", _raise(error))
        call = EditFileTool(tree).acall(
            EditFileInput(path="readme.md", old_string="Title", new_string="T"),
            call_context(EditFileTool(tree)),
        )
    elif site == "replace_file_read":
        monkeypatch.setattr(Path, "read_bytes", _raise(error))
        call = ReplaceFileTool(tree).acall(
            ReplaceFileInput(path="readme.md", content="T"),
            call_context(ReplaceFileTool(tree)),
        )
    elif site == "replace_file_write":
        monkeypatch.setattr(Path, "write_bytes", _raise(error))
        call = ReplaceFileTool(tree).acall(
            ReplaceFileInput(path="readme.md", content="T"),
            call_context(ReplaceFileTool(tree)),
        )
    elif site == "write_file":
        monkeypatch.setattr(Path, "open", _raise(error))
        call = WriteFileTool(tree).acall(
            WriteFileInput(path="new.txt", content="x"),
            call_context(WriteFileTool(tree)),
        )
    elif site == "grep":
        error = _HostileRegexError("bad")
        monkeypatch.setattr(
            grep_tool,
            "re",
            SimpleNamespace(
                IGNORECASE=re.IGNORECASE, error=re.error, compile=_raise(error)
            ),
        )
        call = GrepTool(tree).acall(
            GrepInput(pattern="x"), call_context(GrepTool(tree))
        )
    else:
        error = _HostileArithmetic()
        tool = SimpleCalculatorTool()
        monkeypatch.setattr(tool, "_eval", _raise(error))
        call = tool.acall(CalculatorInput(expression="1/0"), call_context(tool))
    with pytest.raises(ToolInvocationError) as caught:
        await call
    assert caught.value.raw_output == exception_text(error)
    assert len(caught.value.raw_output or "") == 16 * 1024
    assert len(str(caught.value)) < 16 * 1024 + 200


@pytest.mark.asyncio
async def test_an_os_error_reaches_the_model_without_the_host_path(tree, monkeypatch):
    error = PermissionError(13, "Permission denied", "/secret/host/path/readme.md")
    monkeypatch.setattr(Path, "open", _raise(error))
    with pytest.raises(ToolInvocationError) as caught:
        await ReadFileTool(tree).acall(
            ReadFileInput(path="readme.md"), call_context(ReadFileTool(tree))
        )
    assert caught.value.raw_output == "Permission denied"
    assert "/secret/host/path" not in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink semantics")
async def test_grep_reads_no_file_a_link_in_a_granted_prefix_points_outside_it(
    tmp_path,
):
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.security_context import security_manager_scope
    from fairlib.core.security_manager import SecurityManager
    from fairlib.modules.security.local_workspace import LocalWorkspace

    (tmp_path / "public").mkdir()
    (tmp_path / "secret").mkdir()
    (tmp_path / "secret" / "x.txt").write_text("TOPSECRET\n")
    (tmp_path / "public" / "plain.txt").write_text("TOPSECRET is not here\n")
    try:
        os.symlink(tmp_path / "secret" / "x.txt", tmp_path / "public" / "link.txt")
    except OSError:
        pytest.skip("symlinks not permitted in this environment")
    bag = CapabilityBag.from_grants(
        tools=["grep"], path_prefixes=[str(tmp_path / "public")]
    )
    with security_manager_scope(SecurityManager(LocalWorkspace(), capability_bag=bag)):
        out = await GrepTool(tmp_path).acall(
            GrepInput(pattern="TOPSECRET", path="public"),
            call_context(GrepTool(tmp_path)),
        )
        assert isinstance(out, GrepResult)
    assert [m.path for m in out.matches] == ["public/plain.txt"]


@pytest.mark.asyncio
async def test_glob_equal_mtimes_come_back_in_path_order(tree):
    for name in ("c.txt", "a.txt", "b.txt"):
        path = tree / "same" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(name)
        os.utime(path, (3_000_000, 3_000_000))
    for _ in range(3):
        out = await GlobTool(tree).acall(
            GlobInput(pattern="same/*.txt"), call_context(GlobTool(tree))
        )
        assert isinstance(out, GlobMatches)
        assert [m.path for m in out.matches] == [
            "same/a.txt",
            "same/b.txt",
            "same/c.txt",
        ]


class TestWhatAToolDeclaresOfTheHost:
    """A tool whose body reads this host says so, and a code tool names its level."""

    @pytest.mark.parametrize(
        "tool",
        [
            ReadFileTool,
            ListDirTool,
            GlobTool,
            GrepTool,
            WriteFileTool,
            EditFileTool,
            ReplaceFileTool,
            ShellTool,
            RunPythonTool,
            CodeExecutionTool,
            GradeEssayFromRubricTool,
            GradeCodeFromRubricTool,
        ],
    )
    def test_every_rooted_and_grading_tool_reads_the_host(self, tool):
        assert inspect.getattr_static(tool, "reads_host") is True

    @pytest.mark.parametrize(
        "tool", [SimpleCalculatorTool, AdvancedCalculusTool, RAGQueryTool]
    )
    def test_a_tool_whose_body_reads_no_file_does_not(self, tool):
        assert inspect.getattr_static(tool, "reads_host") is False

    @pytest.mark.parametrize("tool", [RunPythonTool, CodeExecutionTool, ShellTool])
    def test_a_code_tool_and_the_shell_declare_the_level_their_runs_take(self, tool):
        assert inspect.getattr_static(tool, "exec_isolation") is IsolationLevel.ISOLATED
        assert inspect.getattr_static(tool, "isolation") is None

    @pytest.mark.parametrize(
        "tool",
        [ReadFileTool, WriteFileTool, GradeEssayFromRubricTool],
    )
    def test_no_other_rooted_tool_does(self, tool):
        assert inspect.getattr_static(tool, "exec_isolation") is None
