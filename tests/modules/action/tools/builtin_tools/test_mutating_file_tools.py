# <NOT_REVIEWED>
"""Tests for the mutating standard file tools: write_file and edit_file.

Confinement is shared with the read-only tools (resolve-then-is_relative_to),
so it is spot-checked here rather than re-proven in full. The behavior under
test is the create-only write contract and the unique-substring edit contract,
both of which fail as typed ToolInvocationErrors rather than guessing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.interfaces.tools import SideEffect, ToolOutput
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.builtin_tools.edit_file import (
    EditFileInput,
    EditFileTool,
)
from fairlib.modules.action.tools.builtin_tools.write_file import (
    WriteFileInput,
    WriteFileTool,
)
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.security.basic_security_manager import BasicSecurityManager


@pytest.fixture()
def tree(tmp_path: Path) -> Path:
    (tmp_path / "notes.txt").write_text("hello world\n")
    (tmp_path / "config.ini").write_text("level = 1\nlevel = 2\n")
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01\x02binary\x00")
    return tmp_path


# --- construction / confinement -------------------------------------------
def test_missing_root_is_configuration_error():
    with pytest.raises(ConfigurationError):
        WriteFileTool(None)


@pytest.mark.parametrize("cls", [WriteFileTool, EditFileTool])
def test_tools_declare_mutating_contract(cls, tree):
    tool = cls(tree)
    assert tool.side_effect is SideEffect.MUTATING
    assert tool.required_capability == "filesystem.write"
    assert issubclass(tool.output_schema, ToolOutput)


@pytest.mark.asyncio
async def test_write_parent_traversal_rejected(tree):
    with pytest.raises(ToolInvocationError):
        await WriteFileTool(tree).acall(
            WriteFileInput(path="../escape.txt", content="x")
        )


# --- write_file ------------------------------------------------------------
@pytest.mark.asyncio
async def test_write_creates_new_file(tree):
    out = await WriteFileTool(tree).acall(
        WriteFileInput(path="sub/new.txt", content="hi\n")
    )
    assert (tree / "sub" / "new.txt").read_text() == "hi\n"
    assert out.path == "sub/new.txt"
    assert out.bytes_written == len("hi\n".encode("utf-8"))


@pytest.mark.asyncio
async def test_write_refuses_overwrite(tree):
    with pytest.raises(ToolInvocationError):
        await WriteFileTool(tree).acall(
            WriteFileInput(path="notes.txt", content="clobber")
        )
    # original untouched
    assert (tree / "notes.txt").read_text() == "hello world\n"


@pytest.mark.asyncio
async def test_write_refuses_existing_dir(tree):
    (tree / "adir").mkdir()
    with pytest.raises(ToolInvocationError):
        await WriteFileTool(tree).acall(WriteFileInput(path="adir", content="x"))


# --- edit_file -------------------------------------------------------------
@pytest.mark.asyncio
async def test_edit_unique_replacement(tree):
    out = await EditFileTool(tree).acall(
        EditFileInput(path="notes.txt", old_string="world", new_string="there")
    )
    assert (tree / "notes.txt").read_text() == "hello there\n"
    assert out.path == "notes.txt"


@pytest.mark.asyncio
async def test_edit_not_found_errors(tree):
    with pytest.raises(ToolInvocationError, match="not found"):
        await EditFileTool(tree).acall(
            EditFileInput(path="notes.txt", old_string="absent", new_string="x")
        )
    assert (tree / "notes.txt").read_text() == "hello world\n"


_SOURCE = (
    "def grade(score):\n"
    "    if score >= 90:\n"
    "        return 'A'\n"
    "    if score >= 80:\n"
    "        return 'B'\n"
    "    return 'C'\n"
)


async def _refusal(tree: Path, old_string: str) -> str:
    """The text of the refusal of an edit whose old_string the file lacks."""
    (tree / "grade.py").write_text(_SOURCE)
    with pytest.raises(ToolInvocationError) as caught:
        await EditFileTool(tree).acall(
            EditFileInput(path="grade.py", old_string=old_string, new_string="x")
        )
    assert (tree / "grade.py").read_text() == _SOURCE
    return str(caught.value)


@pytest.mark.asyncio
async def test_edit_not_found_shows_the_lines_a_whitespace_slip_matches(tree):
    text = await _refusal(tree, "if score >= 80:\n    return 'B'")
    assert "old_string was not found in 'grade.py'" in text
    assert "lines 4-5 when whitespace is ignored" in text
    assert (
        "--- lines 4-5 ---\n    if score >= 80:\n        return 'B'\n--- end ---"
        in text
    )


@pytest.mark.asyncio
async def test_edit_not_found_matches_part_of_a_line_with_whitespace_ignored(tree):
    text = await _refusal(tree, "return  'B'")
    assert "line 5 when whitespace is ignored" in text
    assert "--- line 5 ---\n        return 'B'\n--- end ---" in text


@pytest.mark.asyncio
async def test_edit_not_found_counts_every_place_whitespace_matches(tree):
    text = await _refusal(tree, "if score >=  90:")
    assert "line 2 when whitespace is ignored" in text
    text = await _refusal(tree, "return  'C'")
    assert "line 6 when whitespace is ignored" in text
    (tree / "twice.py").write_text("x = 1\nx = 1\n")
    with pytest.raises(ToolInvocationError) as caught:
        await EditFileTool(tree).acall(
            EditFileInput(path="twice.py", old_string="x  = 1", new_string="y")
        )
    assert "line 1 when whitespace is ignored" in str(caught.value)
    assert "2 places" in str(caught.value)


@pytest.mark.asyncio
async def test_edit_not_found_shows_the_closest_lines(tree):
    text = await _refusal(tree, "if score > 80:\n    return 'b'\n")
    assert "The closest text in the file is at lines 4-5" in text
    assert (
        "--- lines 4-5 ---\n    if score >= 80:\n        return 'B'\n--- end ---"
        in text
    )


@pytest.mark.asyncio
async def test_edit_not_found_with_nothing_close_says_so(tree):
    text = await _refusal(tree, "import itertools")
    assert "No line of the file resembles its first line" in text
    assert "--- " not in text


@pytest.mark.asyncio
async def test_edit_not_found_hint_is_bounded(tree):
    long_line = "value = '" + "v" * 5000 + "'"
    body = "\n".join(f"line_{n} = {n}" for n in range(40))
    (tree / "big.py").write_text(long_line + "\n" + body + "\n")
    old = long_line.replace("value", "valeu") + "\n" + body.replace(" = ", "=")
    with pytest.raises(ToolInvocationError) as caught:
        await EditFileTool(tree).acall(
            EditFileInput(path="big.py", old_string=old, new_string="x")
        )
    text = str(caught.value)
    assert "The closest text in the file is at lines 1-41" in text
    assert "[29 more lines]" in text
    assert len(text) < 3000


@pytest.mark.asyncio
async def test_edit_not_found_hint_picks_the_first_of_equal_matches(tree):
    (tree / "same.py").write_text("total = 1\nother = 2\ntotal = 1\n")
    with pytest.raises(ToolInvocationError) as caught:
        await EditFileTool(tree).acall(
            EditFileInput(path="same.py", old_string="totl = 1", new_string="x")
        )
    assert "at line 1, which reads" in str(caught.value)


@pytest.mark.asyncio
async def test_edit_ambiguous_errors(tree):
    with pytest.raises(ToolInvocationError, match="unique"):
        await EditFileTool(tree).acall(
            EditFileInput(path="config.ini", old_string="level", new_string="x")
        )
    # file untouched on a refused edit
    assert (tree / "config.ini").read_text() == "level = 1\nlevel = 2\n"


@pytest.mark.asyncio
async def test_edit_empty_old_string_errors(tree):
    with pytest.raises(ToolInvocationError):
        await EditFileTool(tree).acall(
            EditFileInput(path="notes.txt", old_string="", new_string="x")
        )


@pytest.mark.asyncio
async def test_edit_missing_file_errors(tree):
    with pytest.raises(ToolInvocationError):
        await EditFileTool(tree).acall(
            EditFileInput(path="nope.txt", old_string="a", new_string="b")
        )


@pytest.mark.asyncio
async def test_edit_binary_refused(tree):
    with pytest.raises(ToolInvocationError, match="binary"):
        await EditFileTool(tree).acall(
            EditFileInput(path="blob.bin", old_string="binary", new_string="text")
        )


# --- write/edit byte cap ---------------------------------------------------
@pytest.mark.asyncio
async def test_write_refuses_oversize_content(tree):
    with pytest.raises(ToolInvocationError, match="exceeds"):
        await WriteFileTool(tree, max_bytes=10).acall(
            WriteFileInput(path="big.txt", content="x" * 50)
        )
    assert not (tree / "big.txt").exists()


@pytest.mark.asyncio
async def test_edit_refuses_oversize_result(tree):
    with pytest.raises(ToolInvocationError, match="exceeds"):
        await EditFileTool(tree, max_bytes=10).acall(
            EditFileInput(path="notes.txt", old_string="world", new_string="x" * 50)
        )
    # original untouched when the edit would exceed the cap
    assert (tree / "notes.txt").read_text() == "hello world\n"


@pytest.mark.asyncio
async def test_write_file_allowed_under_egress_allowlist(tree: Path) -> None:
    registry = ToolRegistry()
    registry.register_tool(WriteFileTool(tree))
    mgr = BasicSecurityManager(allowed_egress=[("api.openai.com", 443)])
    ex = ToolExecutor(registry, security_manager=mgr)
    observation = await ex.aexecute(
        "write_file",
        {"path": "allowlisted.txt", "content": "ok"},
    )
    assert observation
    assert (tree / "allowlisted.txt").read_text() == "ok"


@pytest.mark.asyncio
async def test_write_byte_cap_reads_settings(tree, restore_settings_singleton):
    import fairlib.core.config as config_mod

    config_mod.settings.limits.files.max_write_bytes = 4
    with pytest.raises(ToolInvocationError, match="exceeds the 4-byte limit"):
        await WriteFileTool(tree).acall(WriteFileInput(path="new.txt", content="hello"))
    assert not (tree / "new.txt").exists()
    await WriteFileTool(tree).acall(WriteFileInput(path="new.txt", content="hi"))
    assert (tree / "new.txt").read_text() == "hi"
