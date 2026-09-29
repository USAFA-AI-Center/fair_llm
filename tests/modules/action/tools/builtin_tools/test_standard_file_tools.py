"""Tests for the read-only standard file tools (task 6b).

Covers the shared confinement guarantee and each tool's behavior, driven
through the typed contract: a validated input model in, a ToolOutput out, a
ToolInvocationError on failure.
"""

import os
import sys
from pathlib import Path

import pytest

from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.interfaces.security import bounded_tool_request
from fairlib.core.interfaces.tools import SideEffect, StringInput, ToolOutput
from fairlib.core.sandbox import is_json_value
from fairlib.modules.action.tools.builtin_tools.edit_file import EditFileTool
from fairlib.modules.action.tools.builtin_tools.glob_tool import GlobInput, GlobTool
from fairlib.modules.action.tools.builtin_tools.grep_tool import GrepInput, GrepTool
from fairlib.modules.action.tools.builtin_tools.list_dir import (
    ListDirInput,
    ListDirTool,
)
from fairlib.modules.action.tools.builtin_tools.read_file import (
    ReadFileInput,
    ReadFileTool,
)
from fairlib.modules.action.tools.builtin_tools.write_file import WriteFileTool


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
        await tool.acall(ReadFileInput(path="../readme.md"))


@pytest.mark.asyncio
async def test_absolute_path_rejected(tree):
    tool = ReadFileTool(tree)
    with pytest.raises(ToolInvocationError):
        await tool.acall(ReadFileInput(path="/etc/passwd"))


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
        await tool.acall(ReadFileInput(path="escape.txt"))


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
    out = await ReadFileTool(tree).acall(ReadFileInput(path="readme.md"))
    assert out.content == "# Title\nline two\nline three"
    assert out.total_lines == 3
    assert out.truncated is False
    assert "readme.md" in out.render()


@pytest.mark.asyncio
async def test_read_file_window(tree):
    out = await ReadFileTool(tree).acall(
        ReadFileInput(path="readme.md", offset=1, limit=1)
    )
    assert out.content == "line two"
    assert out.start_line == 1
    assert out.returned_lines == 1
    assert out.truncated is True  # lines remain after the window


@pytest.mark.asyncio
async def test_read_file_binary_refused(tree):
    with pytest.raises(ToolInvocationError):
        await ReadFileTool(tree).acall(ReadFileInput(path="data/blob.bin"))


@pytest.mark.asyncio
async def test_read_file_missing(tree):
    with pytest.raises(ToolInvocationError):
        await ReadFileTool(tree).acall(ReadFileInput(path="nope.md"))


@pytest.mark.asyncio
async def test_read_file_on_directory_errors(tree):
    with pytest.raises(ToolInvocationError):
        await ReadFileTool(tree).acall(ReadFileInput(path="src"))


@pytest.mark.asyncio
async def test_read_file_byte_cap_truncates(tree):
    big = tree / "big.txt"
    big.write_text("\n".join(f"line {i}" for i in range(1000)))
    out = await ReadFileTool(tree, max_bytes=50).acall(ReadFileInput(path="big.txt"))
    assert out.truncated is True
    assert out.size_bytes > 50


# list_dir ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_list_dir_root_and_signals(tree):
    out = await ListDirTool(tree).acall(ListDirInput())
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
        await ListDirTool(tree).acall(ListDirInput(path="readme.md"))


# glob --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_glob_recursive_python_files(tree):
    out = await GlobTool(tree).acall(GlobInput(pattern="**/*.py"))
    paths = {m.path for m in out.matches}
    assert paths == {"src/alpha.py", "src/beta.py"}


@pytest.mark.asyncio
async def test_glob_sorted_newest_first(tree):
    # Make beta newer than alpha; it must come first.
    alpha = tree / "src" / "alpha.py"
    beta = tree / "src" / "beta.py"
    os.utime(alpha, (1_000_000, 1_000_000))
    os.utime(beta, (2_000_000, 2_000_000))
    out = await GlobTool(tree).acall(GlobInput(pattern="src/*.py"))
    assert [m.path for m in out.matches] == ["src/beta.py", "src/alpha.py"]


@pytest.mark.asyncio
async def test_glob_limit_truncates(tree):
    out = await GlobTool(tree).acall(GlobInput(pattern="**/*.py", limit=1))
    assert len(out.matches) == 1
    assert out.truncated is True


@pytest.mark.asyncio
async def test_glob_absolute_pattern_rejected(tree):
    with pytest.raises(ToolInvocationError):
        await GlobTool(tree).acall(GlobInput(pattern="/etc/*"))


@pytest.mark.asyncio
async def test_glob_no_matches(tree):
    out = await GlobTool(tree).acall(GlobInput(pattern="**/*.rs"))
    assert out.matches == []
    assert "No matches" in out.render()


# grep --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_grep_finds_matches_with_summary(tree):
    out = await GrepTool(tree).acall(GrepInput(pattern=r"def target"))
    assert out.matches[0].path == "src/alpha.py"
    assert out.matches[0].line_number == 3
    assert out.file_summaries[0].match_count == 1


@pytest.mark.asyncio
async def test_grep_ignore_case(tree):
    sensitive = await GrepTool(tree).acall(GrepInput(pattern="target"))
    insensitive = await GrepTool(tree).acall(
        GrepInput(pattern="target", ignore_case=True)
    )
    # Case-insensitive also catches "TARGET" in beta.py's comment.
    assert len(insensitive.matches) > len(sensitive.matches)


@pytest.mark.asyncio
async def test_grep_glob_filter_scopes_files(tree):
    out = await GrepTool(tree).acall(GrepInput(pattern="i", glob="*.txt"))
    assert all(m.path.endswith(".txt") for m in out.matches)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_glob", ["**/*.md,**/*.txt", "src**/*.py"])
async def test_grep_invalid_glob_is_a_typed_error_naming_a_valid_glob(tree, bad_glob):
    """A glob pathlib refuses is a ToolInvocationError saying what a glob is."""
    with pytest.raises(ToolInvocationError) as caught:
        await GrepTool(tree).acall(GrepInput(pattern="def", glob=bad_glob))
    message = str(caught.value)
    assert caught.value.tool_name == "grep"
    assert f"Invalid glob '{bad_glob}'" in message
    assert "one pattern per call" in message
    assert "'**' stands alone" in message


@pytest.mark.asyncio
async def test_glob_invalid_pattern_names_a_valid_glob(tree):
    """The glob tool refuses the same way, with the same explanation."""
    with pytest.raises(ToolInvocationError) as caught:
        await GlobTool(tree).acall(GlobInput(pattern="**/*.md,**/*.txt"))
    assert caught.value.tool_name == "glob"
    assert "Invalid glob '**/*.md,**/*.txt'" in str(caught.value)
    assert "one pattern per call" in str(caught.value)


@pytest.mark.asyncio
async def test_grep_path_scopes_search(tree):
    out = await GrepTool(tree).acall(GrepInput(pattern="second", path="data"))
    assert all(m.path.startswith("data/") for m in out.matches)


@pytest.mark.asyncio
async def test_grep_skips_binary(tree):
    out = await GrepTool(tree).acall(GrepInput(pattern="binary"))
    # blob.bin contains the bytes "binary" but is binary and must be skipped.
    assert all(not m.path.endswith(".bin") for m in out.matches)


@pytest.mark.asyncio
async def test_grep_invalid_regex(tree):
    with pytest.raises(ToolInvocationError):
        await GrepTool(tree).acall(GrepInput(pattern="("))


@pytest.mark.asyncio
async def test_grep_max_matches_truncates(tree):
    out = await GrepTool(tree).acall(GrepInput(pattern=".", max_matches=2))
    assert len(out.matches) == 2
    assert out.truncated is True


@pytest.mark.asyncio
async def test_read_file_byte_cap_reads_settings(tree, restore_settings_singleton):
    import fairlib.core.config as config_mod

    config_mod.settings.limits.files.max_read_bytes = 7
    out = await ReadFileTool(tree).acall(ReadFileInput(path="readme.md"))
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
    request = bounded_tool_request(cls(tree), StringInput(input="x"))
    assert request["construction"] == cls(tree).bounded_construction()


@pytest.mark.parametrize("cls", [ReadFileTool, WriteFileTool, EditFileTool])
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


def test_a_shell_tool_is_rebuilt_in_the_child_from_its_root_and_programs(tree):
    from fairlib.modules.action.tools.builtin_tools.shell_tool import (
        ShellInput,
        ShellTool,
    )

    tool = ShellTool(tree)
    request = bounded_tool_request(tool, ShellInput(command="echo x"))
    construction = request["construction"]
    assert construction == {
        "root": str(tool.root),
        "executables": list(tool.executables),
    }
    rebuilt = ShellTool(**construction)  # type: ignore[arg-type]
    assert rebuilt.bounded_construction() == construction
