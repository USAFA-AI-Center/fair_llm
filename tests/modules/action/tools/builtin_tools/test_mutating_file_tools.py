# tests/modules/action/tools/builtin_tools/test_mutating_file_tools.py
"""Tests for the mutating standard file tools: write_file, edit_file and replace_file.

Confinement is shared with the read-only tools (resolve-then-is_relative_to),
so it is spot-checked here rather than re-proven in full. The behavior under
test is the create-only write contract and the unique-substring edit contract,
both of which fail as typed ToolInvocationErrors rather than guessing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.message import Message
from fairlib.core.security_manager import SecurityManager
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import SideEffect, ToolOutput
from fairlib.modules.action.tools.builtin_tools.edit_file import (
    EditFileInput,
    EditFileTool,
    EditResult,
)
from fairlib.modules.action.tools.builtin_tools.read_file import (
    FileContent,
    ReadFileInput,
    ReadFileTool,
)
from fairlib.modules.action.tools.builtin_tools.replace_file import (
    ReplaceFileInput,
    ReplaceFileTool,
    ReplaceResult,
)
from fairlib.modules.action.tools.builtin_tools.write_file import (
    WriteFileInput,
    WriteFileTool,
    WriteResult,
)
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.dispatching import dispatch_one
from tests.tool_context import call_context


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


@pytest.mark.parametrize("cls", [WriteFileTool, EditFileTool, ReplaceFileTool])
def test_tools_declare_mutating_contract(cls, tree):
    tool = cls(tree)
    assert tool.side_effect is SideEffect.MUTATING
    assert tool.required_capability == "filesystem.write"
    assert issubclass(tool.output_schema, ToolOutput)


@pytest.mark.asyncio
async def test_write_parent_traversal_rejected(tree):
    with pytest.raises(ToolInvocationError):
        await WriteFileTool(tree).acall(
            WriteFileInput(path="../escape.txt", content="x"),
            call_context(WriteFileTool(tree)),
        )


# --- write_file ------------------------------------------------------------
@pytest.mark.asyncio
async def test_write_creates_new_file(tree):
    out = await WriteFileTool(tree).acall(
        WriteFileInput(path="sub/new.txt", content="hi\n"),
        call_context(WriteFileTool(tree)),
    )
    assert isinstance(out, WriteResult)
    assert (tree / "sub" / "new.txt").read_text() == "hi\n"
    assert out.path == "sub/new.txt"
    assert out.bytes_written == len("hi\n".encode("utf-8"))


@pytest.mark.asyncio
async def test_write_refuses_overwrite(tree):
    with pytest.raises(ToolInvocationError) as caught:
        await WriteFileTool(tree).acall(
            WriteFileInput(path="notes.txt", content="clobber"),
            call_context(WriteFileTool(tree)),
        )
    assert str(caught.value) == "File 'notes.txt' already exists."
    # original untouched
    assert (tree / "notes.txt").read_text() == "hello world\n"


@pytest.mark.asyncio
async def test_write_refuses_existing_dir(tree):
    (tree / "adir").mkdir()
    with pytest.raises(ToolInvocationError):
        await WriteFileTool(tree).acall(
            WriteFileInput(path="adir", content="x"), call_context(WriteFileTool(tree))
        )


@pytest.mark.asyncio
async def test_write_shows_the_created_file_whole(tree):
    out = await WriteFileTool(tree).acall(
        WriteFileInput(path="new.py", content="a = 1\nb = 2\n"),
        call_context(WriteFileTool(tree)),
    )
    assert isinstance(out, WriteResult)
    assert (out.total_lines, out.shown_first, out.shown_last) == (2, 1, 2)
    assert out.render() == (
        "Created new.py (12 bytes). The whole file now reads:\n"
        "--- lines 1-2 ---\na = 1\nb = 2\n--- end ---"
    )


@pytest.mark.asyncio
async def test_write_of_an_empty_file_says_it_is_empty(tree):
    out = await WriteFileTool(tree).acall(
        WriteFileInput(path="new.py", content=""), call_context(WriteFileTool(tree))
    )
    assert out.render() == "Created new.py (0 bytes). The file is now empty."


@pytest.mark.asyncio
async def test_write_of_a_long_file_shows_its_first_100_lines(tree):
    content = _BIG[: _BIG.index("line 151\n")]
    out = await WriteFileTool(tree).acall(
        WriteFileInput(path="big.py", content=content),
        call_context(WriteFileTool(tree)),
    )
    assert out.render() == (
        f"Created big.py ({len(content)} bytes). The file has 150 lines; lines "
        "1-100 now read:\n--- lines 1-100 ---\n"
        f"{_big_lines(content, 1, 100)}\n--- end ---\n"
        "The rest of the file is not shown: read lines 101-150 (start_line 101, "
        "limit 50)."
    )


@pytest.mark.asyncio
async def test_write_shows_the_first_lines_that_fit_the_cap(tree):
    out = await WriteFileTool(tree).acall(
        WriteFileInput(path="wide.py", content=_WIDE), call_context(WriteFileTool(tree))
    )
    assert isinstance(out, WriteResult)
    assert (out.shown_first, out.shown_last) == (1, 39)
    assert out.render().endswith(
        "--- end ---\nThe rest of the file is not shown: read lines 40-300 "
        "(start_line 40, limit 261)."
    )
    assert f"\n{_big_lines(_WIDE, 1, 39)}\n" in out.render()


@pytest.mark.asyncio
async def test_write_names_a_first_line_too_long_to_show(tree):
    content = "x" * 9000 + "\nb = 2\n"
    out = await WriteFileTool(tree).acall(
        WriteFileInput(path="new.py", content=content),
        call_context(WriteFileTool(tree)),
    )
    assert isinstance(out, WriteResult)
    assert out.excerpt is None
    assert out.render() == (
        "Created new.py (9007 bytes). The file's text is too long to show "
        "here: read line 1 (start_line 1, limit 1)."
    )


# --- edit_file -------------------------------------------------------------
@pytest.mark.asyncio
async def test_edit_unique_replacement(tree):
    out = await EditFileTool(tree).acall(
        EditFileInput(path="notes.txt", old_string="world", new_string="there"),
        call_context(EditFileTool(tree)),
    )
    assert isinstance(out, EditResult)
    assert (tree / "notes.txt").read_text() == "hello there\n"
    assert out.path == "notes.txt"


_LINES = "a = 1\nb = 2\nc = 3\nd = 4\n"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("old_string", "new_string", "edited", "where"),
    [
        ("b = 2", "b = 5", (2, 2), "The edit is at line 2."),
        ("c = 3", "c = 3\nx = 9\ny = 8", (3, 5), "The edit is at lines 3-5."),
        ("a = 1", "a = 0", (1, 1), "The edit is at line 1."),
        ("d = 4", "d = 0", (4, 4), "The edit is at line 4."),
        ("b = 2\nc = 3\n", "bc = 5\n", (2, 2), "The edit is at line 2."),
        (
            "b = 2\n",
            "",
            (2, 1),
            "The edit removed whole lines between line 1 and line 2.",
        ),
        ("2", "", (2, 2), "The edit is at line 2."),
        (
            "a = 1\n",
            "",
            (1, 0),
            "The edit removed whole lines at the start of the file.",
        ),
        (
            "d = 4\n",
            "",
            (4, 3),
            "The edit removed whole lines at the end of the file.",
        ),
    ],
    ids=[
        "one-line",
        "multi-line",
        "first-line",
        "last-line",
        "shorter",
        "deleted-line",
        "deleted-text",
        "deleted-first-line",
        "deleted-last-line",
    ],
)
async def test_edit_shows_a_short_file_whole_and_names_the_edited_lines(
    tree, old_string, new_string, edited, where
):
    """A file of 100 lines or fewer is shown whole as it now reads, and the
    result names the lines the edit changed, or where whole lines were removed."""
    (tree / "lines.py").write_text(_LINES)
    out = await EditFileTool(tree).acall(
        EditFileInput(path="lines.py", old_string=old_string, new_string=new_string),
        call_context(EditFileTool(tree)),
    )
    assert isinstance(out, EditResult)
    updated = _LINES.replace(old_string, new_string)
    assert (tree / "lines.py").read_text() == updated
    assert out.excerpt == updated.removesuffix("\n")
    assert (out.edited_first, out.edited_last) == edited
    assert (out.shown_first, out.shown_last) == (1, updated.count("\n"))
    assert out.total_lines == updated.count("\n")
    assert f" {where} The whole file now reads:\n" in out.render()


@pytest.mark.asyncio
async def test_edit_render_shows_a_short_file_whole(tree):
    (tree / "lines.py").write_text(_LINES)
    out = await EditFileTool(tree).acall(
        EditFileInput(path="lines.py", old_string="b = 2", new_string="b = 5"),
        call_context(EditFileTool(tree)),
    )
    assert out.render() == (
        "Edited lines.py (24 bytes). The edit is at line 2. The whole file now "
        "reads:\n--- lines 1-4 ---\na = 1\nb = 5\nc = 3\nd = 4\n--- end ---"
    )


@pytest.mark.asyncio
async def test_edit_of_the_last_line_of_a_file_without_a_final_newline(tree):
    (tree / "lines.py").write_text("a = 1\nb = 2")
    out = await EditFileTool(tree).acall(
        EditFileInput(path="lines.py", old_string="b = 2", new_string="b = 5"),
        call_context(EditFileTool(tree)),
    )
    assert isinstance(out, EditResult)
    assert out.excerpt == "a = 1\nb = 5"
    assert out.render() == (
        "Edited lines.py (11 bytes). The edit is at line 2. The whole file now "
        "reads:\n--- lines 1-2 ---\na = 1\nb = 5\n--- end ---"
    )


@pytest.mark.asyncio
async def test_edit_that_empties_the_file_says_so(tree):
    (tree / "lines.py").write_text("only\n")
    out = await EditFileTool(tree).acall(
        EditFileInput(path="lines.py", old_string="only\n", new_string=""),
        call_context(EditFileTool(tree)),
    )
    assert out.render() == "Edited lines.py (0 bytes). The file is now empty."


_BIG = "".join(f"line {n}\n" for n in range(1, 301))


def _big_lines(text: str, first: int, last: int) -> str:
    """Lines first to last of text, numbered from 1, joined as the result shows them."""
    return "\n".join(text.split("\n")[first - 1 : last])


async def _edited_big(
    tree: Path, old_string: str, new_string: str, text: str = _BIG
) -> tuple:
    """The result of an edit of a file holding text, and the file after it."""
    (tree / "big.py").write_text(text)
    out = await EditFileTool(tree).acall(
        EditFileInput(path="big.py", old_string=old_string, new_string=new_string),
        call_context(EditFileTool(tree)),
    )
    return out, (tree / "big.py").read_text()


@pytest.mark.asyncio
async def test_edit_of_a_long_file_shows_a_window_centred_on_the_edit(tree):
    out, updated = await _edited_big(tree, "line 150\n", "LINE 150\n")
    assert out.render() == (
        f"Edited big.py ({len(updated)} bytes). The edit is at line 150. The "
        "file has 300 lines; lines 101-200 now read:\n--- lines 101-200 ---\n"
        f"{_big_lines(updated, 101, 200)}\n--- end ---\n"
        "The rest of the file is not shown: read lines 1-100 (start_line 1, "
        "limit 100) and lines 201-300 (start_line 201, limit 100)."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("old_string", "new_string", "shown", "rest"),
    [
        ("line 3\n", "LINE 3\n", (1, 100), "lines 101-300 (start_line 101, limit 200)"),
        ("line 1\n", "LINE 1\n", (1, 100), "lines 101-300 (start_line 101, limit 200)"),
        (
            "line 299\n",
            "LINE 299\n",
            (201, 300),
            "lines 1-200 (start_line 1, limit 200)",
        ),
        (
            "line 300\n",
            "LINE 300\n",
            (201, 300),
            "lines 1-200 (start_line 1, limit 200)",
        ),
    ],
    ids=["near-start", "first-line", "near-end", "last-line"],
)
async def test_a_window_near_either_end_holds_100_lines(
    tree, old_string, new_string, shown, rest
):
    out, updated = await _edited_big(tree, old_string, new_string)
    assert (out.shown_first, out.shown_last) == shown
    assert out.excerpt == _big_lines(updated, *shown)
    rendered = out.render()
    assert f"lines {shown[0]}-{shown[1]} now read:\n" in rendered
    assert rendered.endswith(f"The rest of the file is not shown: read {rest}.")


@pytest.mark.asyncio
async def test_a_window_at_the_last_line_of_a_file_without_a_final_newline(tree):
    out, updated = await _edited_big(
        tree, "line 300", "LINE 300", text=_BIG.removesuffix("\n")
    )
    assert not updated.endswith("\n")
    assert (out.edited_first, out.edited_last) == (300, 300)
    assert (out.shown_first, out.shown_last) == (201, 300)
    assert out.excerpt.endswith("line 299\nLINE 300")
    assert out.render().endswith(
        "The rest of the file is not shown: read lines 1-200 (start_line 1, limit 200)."
    )


@pytest.mark.asyncio
async def test_a_window_after_an_edit_that_shortens_the_file(tree):
    out, _ = await _edited_big(tree, "line 150\nline 151\nline 152\n", "joined\n")
    assert (out.edited_first, out.edited_last) == (150, 150)
    assert out.total_lines == 298
    assert (out.shown_first, out.shown_last) == (101, 200)
    assert out.render().endswith(
        "The rest of the file is not shown: read lines 1-100 (start_line 1, "
        "limit 100) and lines 201-298 (start_line 201, limit 98)."
    )


@pytest.mark.asyncio
async def test_a_window_after_removing_whole_lines_of_a_long_file(tree):
    out, _ = await _edited_big(tree, "line 150\nline 151\n", "")
    assert (out.edited_first, out.edited_last) == (150, 149)
    assert (out.shown_first, out.shown_last) == (101, 200)
    assert " The edit removed whole lines between line 149 and line 150. " in (
        out.render()
    )


@pytest.mark.asyncio
async def test_edited_lines_over_100_show_the_first_100_of_them(tree):
    added = "".join(f"new {n}\n" for n in range(1, 151))
    out, updated = await _edited_big(tree, "line 5\n", added)
    assert out.render() == (
        f"Edited big.py ({len(updated)} bytes). The edit is at lines 5-154. The "
        "file has 449 lines; lines 5-104 now read:\n--- lines 5-104 ---\n"
        f"{_big_lines(updated, 5, 104)}\n--- end ---\n"
        "The edited lines 105-154 are not shown: read them (start_line 105, "
        "limit 50). The rest of the file is not shown: read lines 1-4 "
        "(start_line 1, limit 4) and lines 155-449 (start_line 155, limit 295)."
    )


@pytest.mark.asyncio
async def test_edited_lines_over_100_to_the_end_of_the_file(tree):
    added = "".join(f"new {n}\n" for n in range(1, 102))
    out, _ = await _edited_big(tree, "line 300\n", added)
    assert (out.edited_first, out.edited_last) == (300, 400)
    assert (out.shown_first, out.shown_last) == (300, 399)
    assert out.render().endswith(
        "The edited line 400 is not shown: read it (start_line 400, limit 1). "
        "The rest of the file is not shown: read lines 1-299 (start_line 1, "
        "limit 299)."
    )


@pytest.mark.asyncio
async def test_edit_result_names_a_single_line_too_long_to_show(tree):
    text = "a = 1\n" + "x" * 9000 + "\n"
    out, updated = await _edited_big(tree, "x" * 9000, "y" * 9000, text=text)
    assert out.excerpt is None
    assert out.render() == (
        f"Edited big.py ({len(updated)} bytes). The edit is at line 2. The "
        "file's text there is too long to show here: read line 2 (start_line 2, "
        "limit 1)."
    )


@pytest.mark.asyncio
async def test_a_window_beside_a_line_too_long_to_show_holds_the_edited_line(tree):
    text = "a = 1\n" + "x" * 9000 + "\n"
    out, updated = await _edited_big(tree, "a = 1", "a = 2", text=text)
    assert (out.shown_first, out.shown_last) == (1, 1)
    assert out.render() == (
        f"Edited big.py ({len(updated)} bytes). The edit is at line 1. The file "
        "has 2 lines; line 1 now reads:\n--- line 1 ---\na = 2\n--- end ---\n"
        "The rest of the file is not shown: read line 2 (start_line 2, limit 1)."
    )


# Lines of 200 characters: 39 of them, line ends included, fit the 8000
# characters a result shows.
_WIDE = "".join(f"{n:03d} " + "w" * 196 + "\n" for n in range(1, 301))


@pytest.mark.asyncio
async def test_a_window_too_long_to_show_shrinks_around_the_edit(tree):
    out, updated = await _edited_big(tree, "150 w", "NEW w", text=_WIDE)
    assert (out.edited_first, out.edited_last) == (150, 150)
    assert (out.shown_first, out.shown_last) == (131, 169)
    assert out.excerpt == _big_lines(updated, 131, 169)
    assert len(out.excerpt) <= 8000
    assert out.render() == (
        f"Edited big.py ({len(updated)} bytes). The edit is at line 150. The "
        "file has 300 lines; lines 131-169 now read:\n--- lines 131-169 ---\n"
        f"{_big_lines(updated, 131, 169)}\n--- end ---\n"
        "The rest of the file is not shown: read lines 1-130 (start_line 1, "
        "limit 130) and lines 170-300 (start_line 170, limit 131)."
    )


@pytest.mark.asyncio
async def test_edited_lines_too_long_to_show_together_show_the_first_that_fit(tree):
    added = _WIDE[: 50 * 201]
    out, updated = await _edited_big(tree, "b = 2\n", added, text=_LINES)
    assert (out.edited_first, out.edited_last) == (2, 51)
    assert (out.shown_first, out.shown_last) == (2, 40)
    assert out.render() == (
        f"Edited big.py ({len(updated)} bytes). The edit is at lines 2-51. The "
        "file has 53 lines; lines 2-40 now read:\n--- lines 2-40 ---\n"
        f"{_big_lines(updated, 2, 40)}\n--- end ---\n"
        "The edited lines 41-51 are not shown: read them (start_line 41, limit "
        "11). The rest of the file is not shown: read line 1 (start_line 1, "
        "limit 1) and lines 52-53 (start_line 52, limit 2)."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "separator",
    ["\x0c", "\x1c", "\u2028"],
    ids=["form-feed", "file-separator", "line-separator"],
)
async def test_edit_numbers_lines_as_read_file_does(tree, separator):
    """A line end other than a newline starts a line for edit_file as for read_file."""
    text = f"a = 1{separator}b = 2\nc = 3\nc = 3\nd = 4\n"
    (tree / "sep.py").write_text(text, encoding="utf-8")
    tool = EditFileTool(tree)
    read = await ReadFileTool(tree).acall(
        ReadFileInput(path="sep.py"), call_context(ReadFileTool(tree))
    )
    assert isinstance(read, FileContent)
    assert read.content.split("\n")[2:4] == ["c = 3", "c = 3"]

    with pytest.raises(ToolInvocationError) as ambiguous:
        await tool.acall(
            EditFileInput(path="sep.py", old_string="c = 3", new_string="x"),
            call_context(tool),
        )
    assert "starting at lines 3 and 4;" in str(ambiguous.value)
    with pytest.raises(ToolInvocationError) as unchanged:
        await tool.acall(
            EditFileInput(path="sep.py", old_string="d = 4", new_string="d = 4"),
            call_context(tool),
        )
    assert "line 5 of 'sep.py' already reads so." in str(unchanged.value)

    out = await tool.acall(
        EditFileInput(path="sep.py", old_string="d = 4", new_string="d = 0"),
        call_context(tool),
    )
    assert isinstance(out, EditResult)
    assert (out.edited_first, out.edited_last) == (5, 5)
    assert (out.shown_first, out.shown_last, out.total_lines) == (1, 5, 5)
    assert out.excerpt == text.replace("d = 4", "d = 0").removesuffix("\n")
    again = await ReadFileTool(tree).acall(
        ReadFileInput(path="sep.py", start_line=out.edited_first, limit=1),
        call_context(ReadFileTool(tree)),
    )
    assert isinstance(again, FileContent)
    assert again.content == "d = 0"
    assert again.total_lines == out.total_lines


@pytest.mark.asyncio
async def test_a_shift_note_numbers_lines_as_read_file_does(tree):
    (tree / "sep.py").write_text("x = 0\x0cdef f():\n    a = 1\n    b = 2\n")
    out = await EditFileTool(tree).acall(
        EditFileInput(path="sep.py", old_string="a = 1\nb = 2\n", new_string="a = 3\n"),
        call_context(EditFileTool(tree)),
    )
    assert isinstance(out, EditResult)
    assert out.note.startswith("old_string matched lines 3-4 with 4 more spaces")
    assert (out.edited_first, out.edited_last) == (3, 3)


@pytest.mark.asyncio
async def test_edit_reads_the_file_once(tree, monkeypatch):
    """The excerpt comes from the text the edit already holds."""
    reads = []
    real_read_bytes = Path.read_bytes

    def counting_read_bytes(self, *args, **kwargs):
        reads.append(self.name)
        return real_read_bytes(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", counting_read_bytes)
    await EditFileTool(tree).acall(
        EditFileInput(path="notes.txt", old_string="world", new_string="there"),
        call_context(EditFileTool(tree)),
    )
    assert reads == ["notes.txt"]


@pytest.mark.asyncio
async def test_edit_not_found_errors(tree):
    with pytest.raises(ToolInvocationError, match="not found"):
        await EditFileTool(tree).acall(
            EditFileInput(path="notes.txt", old_string="absent", new_string="x"),
            call_context(EditFileTool(tree)),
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
            EditFileInput(path="grade.py", old_string=old_string, new_string="x"),
            call_context(EditFileTool(tree)),
        )
    assert (tree / "grade.py").read_text() == _SOURCE
    return str(caught.value)


@pytest.mark.asyncio
async def test_edit_not_found_shows_the_lines_a_whitespace_slip_matches(tree):
    text = await _refusal(tree, "if score >= 80:\n      return 'B'")
    assert "old_string was not found in 'grade.py'" in text
    assert (
        "It matches lines 4-5 when whitespace is ignored, so its indentation or "
        "spacing differs from the file's at its line 2. The file's text there "
        "reads exactly:\n"
    ) in text
    assert (
        "--- lines 4-5 ---\n    if score >= 80:\n        return 'B'\n--- end ---"
        in text
    )


@pytest.mark.asyncio
async def test_edit_not_found_matches_part_of_a_line_with_whitespace_ignored(tree):
    text = await _refusal(tree, "return  'B'")
    assert "line 5 when whitespace is ignored" in text
    assert "--- line 5 ---\n        return 'B'\n--- end ---" in text


_NO_FINAL_LINE_END = "def f(x):\n    y = x\n    return y"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("old_string", "lines"),
    [
        ("    return y\n", "--- line 3 ---\n    return y\n--- end ---"),
        ("return y\n", "--- line 3 ---\n    return y\n--- end ---"),
        (
            "    y = x\n    return y\n",
            "--- lines 2-3 ---\n    y = x\n    return y\n--- end ---",
        ),
    ],
    ids=["whole-line", "part-of-the-line", "two-lines"],
)
async def test_edit_not_found_names_a_line_break_the_last_line_lacks(
    tree, old_string, lines
):
    """old_string is the file's end but for its final line break, which the file has not."""
    refusal = await _refused_edit(tree, _NO_FINAL_LINE_END, old_string, "z")
    assert refusal == (
        "old_string was not found in 'code.py'. old_string ends with a line "
        "break, and line 3 is the file's last line, which has none. The file's "
        f"text there reads exactly:\n{lines}\nCopy old_string from that text."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [_NO_FINAL_LINE_END, _NO_FINAL_LINE_END + "\n"],
    ids=["no-final-line-end", "final-line-end"],
)
async def test_edit_not_found_names_an_indentation_slip_on_the_last_line(tree, text):
    refusal = await _refused_edit(tree, text, "      return y\n", "z")
    assert refusal.startswith(
        "old_string was not found in 'code.py'. It matches line 3 when "
        "whitespace is ignored, so its indentation or spacing differs from the "
        "file's at its line 1."
    )


@pytest.mark.asyncio
async def test_edit_not_found_counts_every_place_whitespace_matches(tree):
    text = await _refusal(tree, "if score >=  90:")
    assert "line 2 when whitespace is ignored" in text
    text = await _refusal(tree, "return  'C'")
    assert "line 6 when whitespace is ignored" in text
    (tree / "twice.py").write_text("x = 1\nx = 1\n")
    with pytest.raises(ToolInvocationError) as caught:
        await EditFileTool(tree).acall(
            EditFileInput(path="twice.py", old_string="x  = 1", new_string="y"),
            call_context(EditFileTool(tree)),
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
    assert "No line of the file resembles a line of old_string." in text
    assert "--- " not in text


@pytest.mark.asyncio
async def test_edit_not_found_hint_picks_the_first_of_equal_matches(tree):
    (tree / "same.py").write_text("total = 1\nother = 2\ntotal = 1\n")
    with pytest.raises(ToolInvocationError) as caught:
        await EditFileTool(tree).acall(
            EditFileInput(path="same.py", old_string="totl = 1", new_string="x"),
            call_context(EditFileTool(tree)),
        )
    assert "The closest text in the file is at line 1;" in str(caught.value)


@pytest.mark.asyncio
async def test_edit_ambiguous_errors(tree):
    with pytest.raises(ToolInvocationError, match="unique"):
        await EditFileTool(tree).acall(
            EditFileInput(path="config.ini", old_string="level", new_string="x"),
            call_context(EditFileTool(tree)),
        )
    # file untouched on a refused edit
    assert (tree / "config.ini").read_text() == "level = 1\nlevel = 2\n"


@pytest.mark.asyncio
async def test_edit_empty_old_string_errors(tree):
    with pytest.raises(ToolInvocationError):
        await EditFileTool(tree).acall(
            EditFileInput(path="notes.txt", old_string="", new_string="x"),
            call_context(EditFileTool(tree)),
        )


@pytest.mark.asyncio
async def test_edit_missing_file_errors(tree):
    with pytest.raises(ToolInvocationError):
        await EditFileTool(tree).acall(
            EditFileInput(path="nope.txt", old_string="a", new_string="b"),
            call_context(EditFileTool(tree)),
        )


@pytest.mark.asyncio
async def test_edit_binary_refused(tree):
    with pytest.raises(ToolInvocationError, match="binary"):
        await EditFileTool(tree).acall(
            EditFileInput(path="blob.bin", old_string="binary", new_string="text"),
            call_context(EditFileTool(tree)),
        )


# edit_file: old_string with the file's indentation removed.
async def _edited(tree: Path, text: str, old_string: str, new_string: str) -> str:
    """The rendered result of an edit of a file holding text, and the file after it."""
    (tree / "code.py").write_text(text)
    out = await EditFileTool(tree).acall(
        EditFileInput(path="code.py", old_string=old_string, new_string=new_string),
        call_context(EditFileTool(tree)),
    )
    return out.render()


async def _refused_edit(tree: Path, text: str, old_string: str, new_string: str) -> str:
    """The text of a refused edit of a file holding text; the file is unchanged."""
    (tree / "code.py").write_text(text)
    with pytest.raises(ToolInvocationError) as caught:
        await EditFileTool(tree).acall(
            EditFileInput(path="code.py", old_string=old_string, new_string=new_string),
            call_context(EditFileTool(tree)),
        )
    assert (tree / "code.py").read_text() == text
    return str(caught.value)


@pytest.mark.asyncio
async def test_edit_applies_a_block_shifted_by_one_indentation(tree):
    rendered = await _edited(
        tree,
        _SOURCE,
        "if score >= 80:\n    return 'B'",
        "if score >= 85:\n    return 'B+'",
    )
    assert (tree / "code.py").read_text() == _SOURCE.replace(
        "    if score >= 80:\n        return 'B'",
        "    if score >= 85:\n        return 'B+'",
    )
    assert rendered.startswith(
        "Edited code.py (112 bytes). old_string matched lines 4-5 with 4 more "
        "spaces on each line; new_string was indented the same way. The edit "
        "is at lines 4-5. The whole file now reads:\n--- lines 1-6 ---\n"
    )


_TWICE = "def a():\n    x = 1\n    y = 2\n\ndef b():\n    x = 1\n    y = 2\n"


@pytest.mark.asyncio
async def test_edit_refuses_a_shifted_block_that_fits_several_places(tree):
    text = await _refused_edit(tree, _TWICE, "x = 1\ny = 2", "x = 3\ny = 4")
    assert "It matches 2 places that way; the first is shown." in text


@pytest.mark.asyncio
async def test_edit_refuses_a_block_whose_lines_shift_by_different_amounts(tree):
    text = await _refused_edit(tree, _SOURCE, "if score >= 80:\n      return 'B'", "x")
    assert "It matches lines 4-5 when whitespace is ignored" in text


@pytest.mark.asyncio
async def test_edit_takes_an_exact_match_over_a_shifted_one(tree):
    text = "x = 1\ny = 2\n\ndef b():\n    x = 1\n    y = 2\n"
    rendered = await _edited(tree, text, "x = 1\ny = 2", "x = 3\ny = 4")
    assert (tree / "code.py").read_text() == text.replace(
        "x = 1\ny = 2", "x = 3\ny = 4", 1
    )
    assert "old_string matched" not in rendered


@pytest.mark.asyncio
async def test_edit_shifts_the_lines_after_a_first_line_that_starts_mid_line(tree):
    text = "def f():\n    total = add(\n        1,\n        2)\n"
    rendered = await _edited(tree, text, "add(\n    1,\n    2)", "add(\n    3,\n    4)")
    assert (tree / "code.py").read_text() == (
        "def f():\n    total = add(\n        3,\n        4)\n"
    )
    assert (
        "old_string matched lines 2-4 with 4 more spaces on each line after the "
        "first; new_string was indented the same way." in rendered
    )


_TABS = "def f():\n\tif x:\n\t\treturn 1\n"


@pytest.mark.asyncio
async def test_edit_shifts_a_tab_indented_block_by_tabs(tree):
    rendered = await _edited(tree, _TABS, "if x:\n\treturn 1", "if x:\n\treturn 2")
    assert (tree / "code.py").read_text() == "def f():\n\tif x:\n\t\treturn 2\n"
    assert "with 1 more tab on each line;" in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("old_string", "new_string"),
    [
        ("if x:\n    return 1", "if x:\n    return 2"),
        ("if x:\n\treturn 1", "if x:\n    return 2"),
    ],
    ids=["old-in-spaces", "new-in-spaces"],
)
async def test_edit_never_mixes_tabs_and_spaces(tree, old_string, new_string):
    await _refused_edit(tree, _TABS, old_string, new_string)


@pytest.mark.asyncio
async def test_edit_keeps_the_blank_lines_of_a_shifted_new_string_blank(tree):
    text = "class A:\n    def f(self):\n        a = 1\n\n        b = 2\n"
    rendered = await _edited(
        tree,
        text,
        "def f(self):\n    a = 1\n\n    b = 2\n",
        "def f(self):\n    a = 10\n\n    b = 20\n",
    )
    assert (tree / "code.py").read_text() == (
        "class A:\n    def f(self):\n        a = 10\n\n        b = 20\n"
    )
    assert "old_string matched lines 2-5 with 4 more spaces" in rendered


# edit_file: an edit that changes nothing.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "old_string", "lines"),
    [
        ("hello world\n", "world", "line 1 of 'code.py' already reads so."),
        (_LINES, "b = 2\nc = 3", "lines 2-3 of 'code.py' already read so."),
        (
            _SOURCE,
            "if score >= 80:\n    return 'B'",
            "lines 4-5 of 'code.py' already read so.",
        ),
        (
            "level = 1\nlevel = 2\n",
            "level",
            "lines 1 and 2 of 'code.py' already read so.",
        ),
    ],
    ids=["one-line", "multi-line", "shifted", "twice"],
)
async def test_edit_refuses_an_old_string_equal_to_its_new_string(
    tree, text, old_string, lines
):
    (tree / "code.py").write_text(text)
    before = (tree / "code.py").read_bytes()
    with pytest.raises(ToolInvocationError) as caught:
        await EditFileTool(tree).acall(
            EditFileInput(path="code.py", old_string=old_string, new_string=old_string),
            call_context(EditFileTool(tree)),
        )
    assert str(caught.value) == (
        "old_string and new_string are the same, so this edit would change "
        f"nothing; {lines}"
    )
    assert (tree / "code.py").read_bytes() == before


# edit_file: the not-found hint.
_BODY = (
    ["def parse(self, text):"]
    + [f"    step_{n} = text[{n}]" for n in range(1, 18)]
    + ["    return text"]
)


@pytest.mark.asyncio
async def test_edit_not_found_shows_a_long_block_whole(tree):
    text = "class Parser:\n" + "".join(f"    {line}\n" for line in _BODY)
    old = "\n".join("  " + line if n == 9 else line for n, line in enumerate(_BODY))
    refusal = await _refused_edit(tree, text, old, "x")
    assert (
        "It matches lines 2-20 when whitespace is ignored, so its indentation or "
        "spacing differs from the file's at its lines 2-19."
    ) in refusal
    shown = "".join(f"    {line}\n" for line in _BODY)
    assert (
        f"--- lines 2-20 ---\n{shown}--- end ---\nCopy old_string from that text."
        in refusal
    )
    assert "more lines" not in refusal


_FUNC = (
    "def parse_duration(text):\n"
    "    total_seconds = 0\n"
    "    parts = re.findall(r'(\\d+)([hms])', text)\n"
    "    for number, unit in parts:\n"
    "        if unit == 'h':\n"
    "            total_seconds += int(number) * 3600\n"
    "        elif unit =='m':\n"
    "            total_seconds += int(number) * 60\n"
    "        elif unit =='s':\n"
    "            total_seconds += int(number)\n"
    "    return total_seconds"
)


@pytest.mark.asyncio
async def test_edit_not_found_finds_the_block_when_only_its_first_line_is_wrong(tree):
    refusal = await _refused_edit(tree, _FUNC + "\n", "import re\n\n" + _FUNC, "x")
    assert (
        "The closest text in the file is at lines 1-11; old_string's line 1 "
        "differs from it, and its other lines match it when whitespace is "
        "ignored. The file's text there reads exactly:\n"
        f"--- lines 1-11 ---\n{_FUNC}\n--- end ---\nCopy old_string from that text."
    ) in refusal


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("old_string", "named"),
    [
        (
            "    if score > 80:\n        return 'B'\n    return 'C'",
            "old_string's line 1 differs from it, and its other lines match it",
        ),
        (
            "    if score > 80:\n        return 'B'\n    return 'D'",
            "old_string's lines 1 and 3 differ from it, and its other line matches it",
        ),
    ],
    ids=["one", "two"],
)
async def test_edit_not_found_names_the_lines_that_differ(tree, old_string, named):
    refusal = await _refused_edit(tree, _SOURCE, old_string, "x")
    assert f"The closest text in the file is at lines 4-6; {named}" in refusal


@pytest.mark.asyncio
async def test_edit_not_found_names_a_very_long_block_by_its_lines(tree):
    body = [f"value_{n} = {n}  # {'x' * 40}" for n in range(300)]
    text = "class Values:\n" + "".join(f"    {line}\n" for line in body)
    old = "\n".join("  " + line if n == 5 else line for n, line in enumerate(body))
    refusal = await _refused_edit(tree, text, old, "x")
    assert "It matches lines 2-301 when whitespace is ignored" in refusal
    assert refusal.endswith(
        "The file's text there is too long to show here: read lines 2-301 "
        "(start_line 2, limit 300) and copy old_string from them."
    )
    assert "--- " not in refusal


# edit_file: an old_string found in several places.
@pytest.mark.asyncio
async def test_edit_ambiguous_names_each_place_with_the_line_before_it(tree):
    with pytest.raises(ToolInvocationError) as caught:
        await EditFileTool(tree).acall(
            EditFileInput(path="config.ini", old_string="level", new_string="x"),
            call_context(EditFileTool(tree)),
        )
    assert str(caught.value) == (
        "old_string appears 2 times in 'config.ini', starting at lines 1 and 2; "
        "it must be unique. Each place is shown with the line before it:\n"
        "--- line 1 ---\nlevel = 1\n"
        "--- lines 1-2 ---\nlevel = 1\nlevel = 2\n"
        "--- end ---\n"
        "Add the lines before or after it to old_string so that it matches one "
        "place only."
    )


@pytest.mark.asyncio
async def test_edit_ambiguous_shows_the_first_few_of_many_places(tree):
    text = "def check(v):\n" + "".join(
        f"    if v == {n}:\n        raise ValueError('bad')\n" for n in range(1, 13)
    )
    (tree / "checks.py").write_text(text)
    with pytest.raises(ToolInvocationError) as caught:
        await EditFileTool(tree).acall(
            EditFileInput(
                path="checks.py", old_string="raise ValueError('bad')", new_string="x"
            ),
            call_context(EditFileTool(tree)),
        )
    refusal = str(caught.value)
    assert refusal.startswith(
        "old_string appears 12 times in 'checks.py', starting at lines 3, 5, 7, "
        "9, 11 and 7 more; it must be unique. The first 5 places are shown, each "
        "with the line before it:\n"
        "--- lines 2-3 ---\n    if v == 1:\n        raise ValueError('bad')\n"
    )
    assert "--- lines 10-11 ---\n    if v == 5:\n" in refusal
    assert "if v == 6:" not in refusal


# edit_file: a one-line old_string that starts after a line's indentation.
_ELIF = "def sign(x):\n    if x > 0:\n        return 1\n    return 0\n"
_ELSE = "def f(x):\n    for c in x:\n        if c:\n            n += 1\n    return n\n"
_DEF = "def f():\n    return 1\n"


def _anchor_refusal(line: int, indentation: str, lines: str, shown: str) -> str:
    """The refusal of a one-line old_string that starts after line's indentation; shown is the line."""
    verb, them = ("does", "it") if lines.startswith("line ") else ("do", "they")
    return (
        f"old_string starts after the indentation that begins line {line} of "
        f"'code.py': {indentation}. new_string's {lines} {verb} not start with "
        f"that indentation, so as written {them} would sit outside line {line}'s "
        f"indentation. {_line_start(line, shown)}"
    )


def _line_start(line: int, shown: str) -> str:
    """How an anchor refusal ends: the line start named, then the line shown or named last."""
    return (
        f"An old_string that starts at the beginning of line {line}, with its "
        f"indentation, places new_string's lines exactly as written. Line {line} "
        f"reads:\n{shown}"
    )


def _one_line(line: int, text: str) -> str:
    """The file's line, numbered line, between the marker lines a refusal shows it in."""
    return f"--- line {line} ---\n{text}\n--- end ---"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "old_string", "new_string", "refusal"),
    [
        (
            _ELIF,
            "return 1",
            "return 1\n    elif x < 0:\n        return -1",
            _anchor_refusal(3, "8 spaces", "line 2", _one_line(3, "        return 1")),
        ),
        (
            _ELSE,
            "n += 1",
            "n += 1\n        else:\n            n -= 1",
            _anchor_refusal(
                4, "12 spaces", "line 2", _one_line(4, "            n += 1")
            ),
        ),
        (
            _DEF,
            "return 1",
            "return 1\n\n\ndef g():\n    return 2",
            _anchor_refusal(2, "4 spaces", "line 4", _one_line(2, "    return 1")),
        ),
        (
            "def f(x):\n    y = x\n    return y\n",
            "y = x",
            "y = x\nz = y\nreturn z",
            _anchor_refusal(2, "4 spaces", "lines 2-3", _one_line(2, "    y = x")),
        ),
        (
            "def f():\n    a = 1\n",
            "a = 1\n",
            "a = 1\nb = 2\n",
            _anchor_refusal(2, "4 spaces", "line 2", _one_line(2, "    a = 1")),
        ),
        (
            "def f():\n\tif x:\n\t\ty()\n",
            "y()",
            "y()\nz()",
            _anchor_refusal(3, "2 tabs", "line 2", _one_line(3, "\t\ty()")),
        ),
        (
            "def f():\n\t    y()\n",
            "y()",
            "y()\nz()",
            _anchor_refusal(
                2, "1 tab and 4 spaces", "line 2", _one_line(2, "\t    y()")
            ),
        ),
        (
            "def f():\n    y()\n",
            "y()",
            "y()\n\tz()\n    w()\nv()",
            _anchor_refusal(2, "4 spaces", "lines 2 and 4", _one_line(2, "    y()")),
        ),
    ],
    ids=[
        "elif",
        "else",
        "top-level-def",
        "relative",
        "final-line-end",
        "tabs",
        "tab-and-spaces",
        "other-kind",
    ],
)
async def test_edit_refuses_a_one_line_anchor_whose_later_lines_leave_its_indentation(
    tree, text, old_string, new_string, refusal
):
    assert await _refused_edit(tree, text, old_string, new_string) == refusal


_IN_IF = "def f():\n    if x:\n        y()\n"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "old_string", "new_string", "refusal"),
    [
        (
            "def f(x):\n    y = x\n    return y\n",
            "y = x",
            "    y = x\n    z = y",
            "old_string starts after the indentation that begins line 2 of "
            "'code.py': 4 spaces. new_string's line 1 starts with 4 spaces where "
            "old_string starts with no indentation, so as written it would begin "
            "with 8 spaces where line 2 begins with 4 spaces. "
            + _line_start(2, _one_line(2, "    y = x")),
        ),
        (
            "def f():\n    a = 1\n",
            "a = 1\n",
            "    a = 2\n",
            "old_string starts after the indentation that begins line 2 of "
            "'code.py': 4 spaces. new_string's line 1 starts with 4 spaces where "
            "old_string starts with no indentation, so as written it would begin "
            "with 8 spaces where line 2 begins with 4 spaces. "
            + _line_start(2, _one_line(2, "    a = 1")),
        ),
        (
            "def f():\n\tif x:\n\t\ty()\n",
            "y()",
            "\ty()\n\t\tz()",
            "old_string starts after the indentation that begins line 3 of "
            "'code.py': 2 tabs. new_string's line 1 starts with 1 tab where "
            "old_string starts with no indentation, so as written it would begin "
            "with 3 tabs where line 3 begins with 2 tabs. "
            + _line_start(3, _one_line(3, "\t\ty()")),
        ),
        (
            _IN_IF,
            "    y()",
            "y()\n        z()",
            "old_string starts after 4 spaces of the indentation that begins line 3 "
            "of 'code.py', which is 8 spaces. new_string's line 1 starts with no "
            "indentation where old_string starts with 4 spaces, so as written it "
            "would begin with 4 spaces where line 3 begins with 8 spaces. "
            + _line_start(3, _one_line(3, "        y()")),
        ),
    ],
    ids=["first-line-indented", "final-line-end", "tabs", "part-of-the-indentation"],
)
async def test_edit_refuses_a_one_line_anchor_whose_first_line_leaves_its_indentation(
    tree, text, old_string, new_string, refusal
):
    """new_string's first line starts with other whitespace than old_string does."""
    assert await _refused_edit(tree, text, old_string, new_string) == refusal


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "old_string", "new_string", "refusal"),
    [
        (
            "def f():\n    a = 1\n",
            "a = 1",
            "    a = 2",
            "old_string starts after the indentation that begins line 2 of "
            "'code.py': 4 spaces. new_string's line 1 starts with 4 spaces where "
            "old_string starts with no indentation, so as written it would begin "
            "with 8 spaces where line 2 begins with 4 spaces. "
            + _line_start(2, _one_line(2, "    a = 1")),
        ),
        (
            _IN_IF,
            "    y()",
            "y()",
            "old_string starts after 4 spaces of the indentation that begins line 3 "
            "of 'code.py', which is 8 spaces. new_string's line 1 starts with no "
            "indentation where old_string starts with 4 spaces, so as written it "
            "would begin with 4 spaces where line 3 begins with 8 spaces. "
            + _line_start(3, _one_line(3, "        y()")),
        ),
    ],
    ids=["indented-again", "part-of-the-indentation"],
)
async def test_edit_refuses_a_one_line_new_string_that_leaves_an_anchors_indentation(
    tree, text, old_string, new_string, refusal
):
    """A new_string with no line break starts with other whitespace than old_string does."""
    assert await _refused_edit(tree, text, old_string, new_string) == refusal


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "old_string", "new_string"),
    [
        ("def f():\n    a = 1\n", "a = 1", "a = 2"),
        (_IN_IF, "    y()", "    z()"),
        ("def f():\n\tif x:\n\t\ty()\n", "\ty()", "\tz()"),
        (_IN_IF, "    y()", ""),
        (_IN_IF, "    y()", "\n        z()"),
    ],
    ids=[
        "after-the-indentation",
        "part-of-the-indentation",
        "tabs",
        "blank-first-line-deleted",
        "blank-first-line-then-indented",
    ],
)
async def test_edit_applies_a_one_line_new_string_that_starts_as_old_string_does(
    tree, text, old_string, new_string
):
    await _edited(tree, text, old_string, new_string)
    assert (tree / "code.py").read_text() == text.replace(old_string, new_string)


@pytest.mark.asyncio
async def test_edit_names_both_the_later_lines_and_the_first_line_that_leave_an_anchor(
    tree,
):
    refusal = await _refused_edit(
        tree, "def f(x):\n    y = x\n    return y\n", "y = x", "    y = x\nz = y"
    )
    assert refusal == (
        "old_string starts after the indentation that begins line 2 of "
        "'code.py': 4 spaces. new_string's line 2 does not start with that "
        "indentation, so as written it would sit outside line 2's indentation. "
        "new_string's line 1 starts with 4 spaces where old_string starts with "
        "no indentation, so as written it would begin with 8 spaces where line 2 "
        "begins with 4 spaces. " + _line_start(2, _one_line(2, "    y = x"))
    )


@pytest.mark.asyncio
async def test_edit_measures_an_anchor_holding_part_of_the_indentation_against_its_line(
    tree,
):
    """Later lines must start with all of line 3's indentation, not the part before old_string."""
    refusal = await _refused_edit(tree, _IN_IF, "    y()", "    y()\n    z()")
    assert refusal == (
        "old_string starts after 4 spaces of the indentation that begins line 3 "
        "of 'code.py', which is 8 spaces. new_string's line 2 does not start "
        "with that indentation, so as written it would sit outside line 3's "
        "indentation. " + _line_start(3, _one_line(3, "        y()"))
    )


@pytest.mark.asyncio
async def test_an_anchor_refusal_reaches_the_model_ending_in_its_line(tree):
    """The shown line comes last, and the closing sentence starts on the line after its end marker."""
    (tree / "code.py").write_text(_IN_IF)
    with pytest.raises(ToolInvocationError) as caught:
        await EditFileTool(tree).acall(
            EditFileInput(path="code.py", old_string="y()", new_string="y()\nz()"),
            call_context(EditFileTool(tree)),
        )
    assert str(caught.value).endswith(
        "exactly as written. Line 3 reads:\n" + _one_line(3, "        y()")
    )
    observation = caught.value.failure_text()
    assert observation.endswith(
        "Line 3 reads:\n--- line 3 ---\n        y()\n--- end ---\nThe call did not "
        "work, and there is no result from it."
    )
    assert "--- end ---." not in observation


@pytest.mark.asyncio
@pytest.mark.parametrize("length", [8000, 8001], ids=["shown", "too-long"])
async def test_edit_shows_an_anchor_line_only_when_it_fits(tree, length):
    """A refusal shows the line whole up to 8000 characters, and otherwise names how to read it."""
    line = "    x = '" + "a" * (length - 10) + "'"
    assert len(line) == length
    refusal = await _refused_edit(
        tree, f"def f():\n{line}\n", line.lstrip(), "x = 1\ny = 2"
    )
    shown = (
        _one_line(2, line)
        if length == 8000
        else "(too long to show here: read line 2 (start_line 2, limit 1))"
    )
    assert refusal == _anchor_refusal(2, "4 spaces", "line 2", shown)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "old_string", "new_string"),
    [
        (
            _ELIF,
            "        return 1",
            "        return 1\n    elif x < 0:\n        return -1",
        ),
        (
            _ELSE,
            "            n += 1",
            "            n += 1\n        else:\n            n -= 1",
        ),
        (_DEF, "    return 1", "    return 1\n\n\ndef g():\n    return 2"),
    ],
    ids=["elif", "else", "top-level-def"],
)
async def test_edit_places_later_lines_as_written_from_an_anchor_at_the_line_start(
    tree, text, old_string, new_string
):
    """The old_string the refusal names applies new_string exactly as written."""
    await _edited(tree, text, old_string, new_string)
    assert (tree / "code.py").read_text() == text.replace(old_string, new_string)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "old_string", "new_string"),
    [
        ("def f():\n    a = 1\n    return a\n", "a = 1", "a = 1\n    b = 2"),
        ("def f():\n    a = 1\n    return a\n", "a = 1", "a = 1\n\n    b = 2"),
        ("def f():\n    a = 1\n    return a\n", "a = 1", "a = 1\n"),
        ("def f():\n    a = 1\n    b = 2\n", "a = 1\n    b = 2", "a = 1\nc = 3"),
        ("def f():\n    x = g(1)\n", "g(1)", "g(1,\n  2)"),
        ("a = 1\nb = 2\n", "a = 1", "a = 1\nc = 3"),
        (_IN_IF, "    y()", "    y()\n        z()"),
        ("def f():\n\tif x:\n\t\ty()\n", "\ty()\n", "\ty()\n\t\tz()\n"),
    ],
    ids=[
        "later-lines-indented",
        "blank-later-line",
        "no-later-text",
        "multi-line-anchor",
        "code-before-the-anchor",
        "no-indentation",
        "part-of-the-indentation",
        "part-of-the-indentation-tabs",
    ],
)
async def test_edit_applies_every_other_exact_match_as_written(
    tree, text, old_string, new_string
):
    rendered = await _edited(tree, text, old_string, new_string)
    assert (tree / "code.py").read_text() == text.replace(old_string, new_string)
    assert "old_string matched" not in rendered


# edit_file: a shifted edit whose new_string holds the line its block opens on.
_NESTED_ELSE = (
    "def f(a, b, c):\n"
    "    if a:\n"
    "        x()\n"
    "    else:\n"
    "        if b:\n"
    "            y()\n"
    "        else:\n"
    "            z()\n"
)
_TRY = "try:\n    import numpy as np\n    HAVE = True\nexcept ImportError:\n    HAVE = False\n"


@pytest.mark.asyncio
async def test_edit_refuses_a_shifted_new_string_that_holds_its_enclosing_line(tree):
    text = "def f(x):\n    a = x\n    b = a\n    return b\n"
    refusal = await _refused_edit(
        tree, text, "b = a\nreturn b", "def f(x):\n    b = a + 1\n    return b"
    )
    assert refusal == (
        "old_string matches lines 3-4 of 'code.py' with 4 more spaces on each "
        "line, inside the block that line 1 opens:\n"
        "--- line 1 ---\ndef f(x):\n--- end ---\n"
        "new_string holds that line, so the edit, which indents new_string the "
        "same way, would put a second copy of it inside that block. An "
        "old_string that starts at line 1 replaces that line too."
    )


@pytest.mark.asyncio
async def test_edit_applies_a_shifted_inner_block_that_holds_no_enclosing_line(tree):
    text = "def f(x):\n    if x:\n        return 1\n    return 0\n"
    rendered = await _edited(tree, text, "if x:\n    return 1", "if x:\n    return 2")
    assert (tree / "code.py").read_text() == (
        "def f(x):\n    if x:\n        return 2\n    return 0\n"
    )
    assert "old_string matched lines 2-3 with 4 more spaces" in rendered


@pytest.mark.asyncio
async def test_edit_applies_a_nested_else_whose_old_string_holds_the_enclosing_else(
    tree,
):
    """new_string holds the enclosing else: no more times than old_string does."""
    await _edited(
        tree,
        _NESTED_ELSE,
        "if b:\n    y()\nelse:\n    z()",
        "if b:\n    y()\nelif c:\n    w()\nelse:\n    z()",
    )
    assert (tree / "code.py").read_text() == _NESTED_ELSE.replace(
        "            y()\n", "            y()\n        elif c:\n            w()\n"
    )


@pytest.mark.asyncio
async def test_edit_compares_the_enclosing_line_without_its_leading_whitespace(tree):
    text = "class A:\n    def m(self):\n        x = 1\n        return x\n"
    refusal = await _refused_edit(
        tree, text, "x = 1\nreturn x", "def m(self):\n    x = 2\n    return x"
    )
    assert (
        "inside the block that line 2 opens:\n--- line 2 ---\n    def m(self):\n"
        in (refusal)
    )
    assert refusal.endswith(
        "An old_string that starts at line 2 replaces that line too."
    )


@pytest.mark.asyncio
async def test_edit_shifted_at_the_first_line_has_no_enclosing_line(tree):
    """A match on the file's first line has no line before it, so it applies."""
    await _edited(tree, "    a = 1\n    b = 2\n", "a = 1\nb = 2", "a = 3\nb = 4")
    assert (tree / "code.py").read_text() == "    a = 3\n    b = 4\n"


@pytest.mark.asyncio
async def test_edit_takes_a_comment_between_the_opener_and_the_match_as_enclosing(
    tree,
):
    """A known limit: the comment is the enclosing line, so a re-typed def nests."""
    text = "def f():\n    x = 1\n# note\n    y = 2\n    z = 3\n"
    await _edited(tree, text, "y = 2\nz = 3", "def f():\n    y = 5\n    z = 6")
    assert (tree / "code.py").read_text() == (
        "def f():\n    x = 1\n# note\n    def f():\n        y = 5\n        z = 6\n"
    )


@pytest.mark.asyncio
async def test_edit_refuses_a_second_block_with_the_enclosing_opener(tree):
    """A known limit: a nested try inside a try is refused like a re-typed one."""
    refusal = await _refused_edit(
        tree,
        _TRY,
        "import numpy as np\nHAVE = True",
        "try:\n    import numpy as np\nexcept ImportError:\n    np = None\n"
        "HAVE = np is not None",
    )
    assert "inside the block that line 1 opens:\n--- line 1 ---\ntry:\n" in refusal


@pytest.mark.asyncio
async def test_edit_applies_a_second_try_sent_with_the_file_indentation(tree):
    """The refused nested try applies exactly when sent with the file's own indentation."""
    new_string = (
        "    try:\n        import numpy as np\n    except ImportError:\n"
        "        np = None\n    HAVE = np is not None"
    )
    old_string = "    import numpy as np\n    HAVE = True"
    await _edited(tree, _TRY, old_string, new_string)
    assert (tree / "code.py").read_text() == _TRY.replace(old_string, new_string)


@pytest.mark.asyncio
async def test_edit_counts_the_enclosing_line_against_old_string(tree):
    """new_string holding the enclosing line more times than old_string is refused."""
    refusal = await _refused_edit(
        tree,
        _NESTED_ELSE,
        "if b:\n    y()\nelse:\n    z()",
        "if b:\n    y()\nelse:\n    z()\nelse:\n    w()",
    )
    assert (
        "new_string holds that line 2 times and old_string 1 time, so the edit, "
        "which indents new_string the same way, would put a second copy of it "
        "inside that block."
    ) in refusal
    assert "--- line 4 ---\n    else:\n--- end ---" in refusal


# edit_file: an old_string with escapes the file's text does not hold.
@pytest.mark.asyncio
async def test_edit_not_found_names_two_backslashes_where_the_file_holds_one(tree):
    text = "def f(t):\n    return re.findall(r'(\\d+)h', t)\n"
    refusal = await _refused_edit(
        tree,
        text,
        "def f(t):\n    return re.findall(r'(\\\\d+)h', t)",
        "def f(t):\n    return re.findall(r'(\\\\d+)m', t)",
    )
    assert refusal.startswith(
        "old_string was not found in 'code.py'. old_string's line 2 holds two "
        "backslashes where the file's line 2 holds one. new_string holds two "
        "backslashes at its line 2. The closest text in the file is at lines 1-2;"
    )


@pytest.mark.asyncio
async def test_edit_not_found_names_a_backslash_and_n_where_the_file_breaks_a_line(
    tree,
):
    text = "def f():\n    a = 1\n    b = 2\n"
    refusal = await _refused_edit(
        tree, text, "    a = 1\\n    b = 2", "    a = 1\\n    b = 3"
    )
    assert refusal.startswith(
        "old_string was not found in 'code.py'. old_string's line 1 holds a "
        "backslash and an n where the file has a line break; read with line "
        "breaks there, it is the file's lines 2-3. new_string holds a backslash "
        "and an n and no line break. "
    )


@pytest.mark.asyncio
async def test_edit_not_found_says_the_indentation_differs_beside_an_escape(tree):
    text = "def f():\n    a = 1\n    b = 2\n"
    refusal = await _refused_edit(tree, text, "a = 1\\nb = 2", "x")
    assert refusal.startswith(
        "old_string was not found in 'code.py'. old_string's line 1 holds a "
        "backslash and an n where the file has a line break; read with line "
        "breaks there, it is the file's lines 2-3. Its indentation or spacing "
        "differs from the file's there too. "
    )


@pytest.mark.asyncio
async def test_edit_not_found_never_flags_a_backslash_n_in_a_new_string_with_line_breaks(
    tree,
):
    text = "def f():\n    a = 1\n    b = 2\n"
    refusal = await _refused_edit(
        tree, text, "    a = 1\\n    b = 2", "    a = 1\n    b = t.split('\\n')"
    )
    assert "old_string's line 1 holds a backslash and an n" in refusal
    assert "new_string holds" not in refusal


@pytest.mark.asyncio
async def test_edit_not_found_names_only_the_escapes_old_string_holds(tree):
    """A backslash pair in new_string is not named when old_string's escape is a line break."""
    text = "def f():\n    a = 1\n    b = 2\n"
    refusal = await _refused_edit(
        tree, text, "    a = 1\\n    b = 2", "    a = 1\n    b = r'\\\\d'"
    )
    assert "new_string holds" not in refusal


@pytest.mark.asyncio
async def test_edit_matches_a_file_that_holds_two_backslashes_exactly(tree):
    text = "p = r'(\\\\d+)'\n"
    await _edited(tree, text, "p = r'(\\\\d+)'", "p = r'(\\d+)'")
    assert (tree / "code.py").read_text() == "p = r'(\\d+)'\n"


@pytest.mark.asyncio
async def test_edit_not_found_says_nothing_of_an_escape_a_file_line_holds_as_written(
    tree,
):
    """old_string's line equals line 1 with whitespace ignored, so no escape is named."""
    text = "x = r'\\\\d'\nx = r'\\d'\n"
    refusal = await _refused_edit(tree, text, "x  = r'\\\\d'", "x")
    assert "backslash" not in refusal
    assert "It matches line 1 when whitespace is ignored" in refusal


@pytest.mark.asyncio
async def test_edit_not_found_gives_no_escape_hint_for_a_swapped_quote(tree):
    """A known limit: only two backslashes and a backslash and n are read once more."""
    text = 'UNITS = {"h": 3600}\n'
    refusal = await _refused_edit(tree, text, "UNITS = {'h': 3600}", "x")
    assert "holds" not in refusal
    assert refusal.startswith(
        "old_string was not found in 'code.py'. The closest text in the file is at "
        "line 1;"
    )


# edit_file: a file's line ends.
async def _bytes_edit(
    tree: Path, data: bytes, old_string: str, new_string: str
) -> Tuple[Union[EditResult, str], bytes]:
    """An edit of a file holding data: its result or its refusal text, and the file's bytes after it."""
    (tree / "code.py").write_bytes(data)
    try:
        out = await EditFileTool(tree).acall(
            EditFileInput(path="code.py", old_string=old_string, new_string=new_string),
            call_context(EditFileTool(tree)),
        )
    except ToolInvocationError as caught:
        return str(caught), (tree / "code.py").read_bytes()
    assert isinstance(out, EditResult)
    return out, (tree / "code.py").read_bytes()


def _crlf(text: str) -> str:
    """text with each line feed written as a carriage return and a line feed."""
    return text.replace("\n", "\r\n")


_STRING_ENDS = pytest.mark.parametrize(
    "crlf_strings", [False, True], ids=["lf-strings", "crlf-strings"]
)


@pytest.mark.asyncio
@_STRING_ENDS
@pytest.mark.parametrize(
    ("old_string", "new_string"),
    [
        ("return 'B'", "return 'B+'"),
        (
            "    if score >= 80:\n        return 'B'\n",
            "    if score >= 85:\n        return 'B+'\n    if score >= 80:\n"
            "        return 'B'\n",
        ),
        ("if score >= 80:\n    return 'B'", "if score >= 85:\n    return 'B+'"),
        ("    if score >= 80:\n        return 'B'\n", ""),
    ],
    ids=["one-line", "block", "shifted", "removed-lines"],
)
async def test_edit_of_a_crlf_file_keeps_crlf_on_every_line(
    tree, old_string, new_string, crlf_strings
):
    """The edited lines and the others end with CRLF; old_string and new_string may hold CRLF too."""
    lf_out, lf_after = await _bytes_edit(
        tree, _SOURCE.encode("utf-8"), old_string, new_string
    )
    assert isinstance(lf_out, EditResult)
    if crlf_strings:
        old_string, new_string = _crlf(old_string), _crlf(new_string)
    out, after = await _bytes_edit(
        tree, _crlf(_SOURCE).encode("utf-8"), old_string, new_string
    )
    assert isinstance(out, EditResult)
    assert after == lf_after.replace(b"\n", b"\r\n")
    assert b"\r\r" not in after
    assert out.bytes_written == len(after)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "old_string", "new_string"),
    [
        (_SOURCE, "if score >= 80:\n    return 'B'", "if score >= 85:\n    return 'B'"),
        (
            "".join(f"line_{n} = {n}\n" for n in range(1, 151)),
            "line_120 = 120\nline_121 = 121\n",
            "line_120 = 0\n",
        ),
    ],
    ids=["short-file", "long-file"],
)
async def test_edit_of_a_crlf_file_shows_what_the_lf_file_shows(
    tree, text, old_string, new_string
):
    """The shown text and every line number match the LF file's; only the byte count differs."""
    lf_out, _ = await _bytes_edit(tree, text.encode("utf-8"), old_string, new_string)
    out, after = await _bytes_edit(
        tree, _crlf(text).encode("utf-8"), _crlf(old_string), _crlf(new_string)
    )
    assert isinstance(lf_out, EditResult) and isinstance(out, EditResult)
    assert out.model_dump(exclude={"bytes_written"}) == lf_out.model_dump(
        exclude={"bytes_written"}
    )
    assert out.bytes_written == len(after) > lf_out.bytes_written
    assert out.render() == lf_out.render().replace(
        f"({lf_out.bytes_written} bytes)", f"({out.bytes_written} bytes)", 1
    )


@pytest.mark.asyncio
@_STRING_ENDS
@pytest.mark.parametrize(
    ("text", "old_string", "new_string", "refusal"),
    [
        (_SOURCE, "if score >= 70:\n    return 'C'", "x", "was not found"),
        (
            _ELIF,
            "return 1",
            "return 1\n    elif x < 0:\n        return -1",
            "starts after the indentation that begins line 3",
        ),
        (
            "def f(x):\n    a = x\n    b = a\n    return b\n",
            "b = a\nreturn b",
            "def f(x):\n    b = a + 1\n    return b",
            "An old_string that starts at line 1 replaces that line too.",
        ),
        (
            "def f(t):\n    return re.findall(r'(\\d+)h', t)\n",
            "def f(t):\n    return re.findall(r'(\\\\d+)h', t)",
            "def f(t):\n    return re.findall(r'(\\\\d+)m', t)",
            "new_string holds two backslashes at its line 2.",
        ),
        (_TWICE, "    x = 1\n", "    x = 9\n", "appears 2 times"),
        (_SOURCE, "    return 'C'\n", "    return 'C'\n", "line 6 of 'code.py'"),
    ],
    ids=[
        "not-found",
        "after-indentation",
        "enclosing-line",
        "escapes",
        "ambiguous",
        "unchanged",
    ],
)
async def test_edit_refuses_a_crlf_file_as_it_refuses_the_lf_file(
    tree, text, old_string, new_string, refusal, crlf_strings
):
    """Every refusal of a CRLF file reads as the LF file's, and the file keeps its bytes."""
    lf_refusal, _ = await _bytes_edit(
        tree, text.encode("utf-8"), old_string, new_string
    )
    assert isinstance(lf_refusal, str) and refusal in lf_refusal
    if crlf_strings:
        old_string, new_string = _crlf(old_string), _crlf(new_string)
    data = _crlf(text).encode("utf-8")
    crlf_refusal, after = await _bytes_edit(tree, data, old_string, new_string)
    assert crlf_refusal == lf_refusal
    assert after == data


@pytest.mark.asyncio
async def test_edit_keeps_an_lf_file_lf(tree):
    out, after = await _bytes_edit(
        tree, _SOURCE.encode("utf-8"), "return 'B'", "return 'B+'"
    )
    assert isinstance(out, EditResult)
    assert after == _SOURCE.replace("'B'", "'B+'").encode("utf-8")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("data", "written"),
    [
        (b"a = 1\r\nb = 2\nc = 3\r\n", b"a = 1\nb = 0\nc = 3\n"),
        (b"a = 1\rb = 2\rc = 3\r", b"a = 1\nb = 0\nc = 3\n"),
        (b"a = 1\r\nb = 2\rc = 3", b"a = 1\nb = 0\nc = 3"),
        (b"b = 2", b"b = 0"),
    ],
    ids=["crlf-and-lf", "lone-cr", "crlf-and-lone-cr", "no-line-end"],
)
async def test_edit_reads_and_writes_each_line_end_of_another_file_as_lf(
    tree, data, written
):
    """A file whose line ends are not all CRLF is read with each CR or CRLF as LF, and written so."""
    out, after = await _bytes_edit(tree, data, "b = 2", "b = 0")
    assert isinstance(out, EditResult)
    assert after == written
    assert out.bytes_written == len(written)


# --- write/edit byte cap ---------------------------------------------------
@pytest.mark.asyncio
async def test_write_refuses_oversize_content(tree):
    with pytest.raises(ToolInvocationError, match="exceeds"):
        await WriteFileTool(tree, max_bytes=10).acall(
            WriteFileInput(path="big.txt", content="x" * 50),
            call_context(WriteFileTool(tree, max_bytes=10)),
        )
    assert not (tree / "big.txt").exists()


@pytest.mark.asyncio
async def test_edit_refuses_oversize_result(tree):
    with pytest.raises(ToolInvocationError, match="exceeds"):
        await EditFileTool(tree, max_bytes=10).acall(
            EditFileInput(path="notes.txt", old_string="world", new_string="x" * 50),
            call_context(EditFileTool(tree, max_bytes=10)),
        )
    # original untouched when the edit would exceed the cap
    assert (tree / "notes.txt").read_text() == "hello world\n"


@pytest.mark.asyncio
async def test_write_file_allowed_under_egress_allowlist(tree: Path) -> None:
    registry = ToolRegistry()
    registry.register_tool(WriteFileTool(tree))
    mgr = SecurityManager(LocalWorkspace(), allowed_egress=[("api.openai.com", 443)])
    ex = ToolExecutor(registry, security_manager=mgr)
    observation = await dispatch_one(
        ex,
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
        await WriteFileTool(tree).acall(
            WriteFileInput(path="new.txt", content="hello"),
            call_context(WriteFileTool(tree)),
        )
    assert not (tree / "new.txt").exists()
    await WriteFileTool(tree).acall(
        WriteFileInput(path="new.txt", content="hi"), call_context(WriteFileTool(tree))
    )
    assert (tree / "new.txt").read_text() == "hi"


# --- replace_file ----------------------------------------------------------
@pytest.mark.asyncio
async def test_replace_rewrites_an_existing_file_and_shows_it(tree):
    out = await ReplaceFileTool(tree).acall(
        ReplaceFileInput(path="notes.txt", content="a = 1\nb = 2\n"),
        call_context(ReplaceFileTool(tree)),
    )
    assert isinstance(out, ReplaceResult)
    assert (tree / "notes.txt").read_text() == "a = 1\nb = 2\n"
    assert (out.path, out.bytes_written, out.total_lines) == ("notes.txt", 12, 2)
    assert out.render() == (
        "Replaced notes.txt (12 bytes). The whole file now reads:\n"
        "--- lines 1-2 ---\na = 1\nb = 2\n--- end ---"
    )


@pytest.mark.asyncio
async def test_replace_writes_the_same_file_in_place(tree):
    before = (tree / "notes.txt").stat().st_ino
    await ReplaceFileTool(tree).acall(
        ReplaceFileInput(path="notes.txt", content="new text\n"),
        call_context(ReplaceFileTool(tree)),
    )
    assert (tree / "notes.txt").stat().st_ino == before


@pytest.mark.asyncio
async def test_replace_with_empty_content_says_the_file_is_empty(tree):
    out = await ReplaceFileTool(tree).acall(
        ReplaceFileInput(path="notes.txt", content=""),
        call_context(ReplaceFileTool(tree)),
    )
    assert (tree / "notes.txt").read_text() == ""
    assert out.render() == "Replaced notes.txt (0 bytes). The file is now empty."


def _snapshot(root: Path) -> dict:
    """Every path under root with its bytes, None for a directory."""
    return {
        path.relative_to(root).as_posix(): (
            None if path.is_dir() else path.read_bytes()
        )
        for path in sorted(root.rglob("*"))
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "content", "max_bytes", "message"),
    [
        (
            "nope.txt",
            "x",
            None,
            "File 'nope.txt' does not exist. Paths are relative to the tool's "
            "root directory '{root}': the path of a file directly inside it has "
            "the form 'notes.txt', not '{root}/notes.txt'.",
        ),
        ("adir", "x", None, "Path 'adir' is a directory, not a file."),
        ("../escape.txt", "x", None, None),
        (
            "blob.bin",
            "text",
            None,
            "File 'blob.bin' appears to be binary; refusing to replace.",
        ),
        (
            "notes.txt",
            "x" * 50,
            10,
            "Refusing to write 'notes.txt': 50 bytes exceeds the 10-byte limit "
            "for this tool.",
        ),
        (
            "notes.txt",
            "hello world\n",
            None,
            "content is the same as the file's current text, so this would "
            "change nothing.",
        ),
    ],
    ids=["missing", "directory", "outside-root", "binary", "over-cap", "unchanged"],
)
async def test_replace_refusals_leave_every_file_unchanged(
    tmp_path, path, content, max_bytes, message
):
    # The tool's root sits one level down, so the snapshot of tmp_path also
    # sees a write that escapes the root, and reads only this test's files.
    tree = tmp_path / "root"
    tree.mkdir()
    (tree / "notes.txt").write_text("hello world\n")
    (tree / "blob.bin").write_bytes(b"\x00\x01\x02binary\x00")
    (tree / "adir").mkdir()
    before = _snapshot(tmp_path)
    with pytest.raises(ToolInvocationError) as caught:
        await ReplaceFileTool(tree, max_bytes=max_bytes).acall(
            ReplaceFileInput(path=path, content=content),
            call_context(ReplaceFileTool(tree, max_bytes=max_bytes)),
        )
    if message is not None:
        assert str(caught.value) == message.format(root=tree.name)
    assert caught.value.tool_name == "replace_file"
    assert _snapshot(tmp_path) == before


@pytest.mark.asyncio
async def test_replace_of_a_long_file_shows_its_first_100_lines(tree):
    (tree / "big.py").write_text("old\n")
    out = await ReplaceFileTool(tree).acall(
        ReplaceFileInput(path="big.py", content=_BIG[: _BIG.index("line 151\n")]),
        call_context(ReplaceFileTool(tree)),
    )
    updated = (tree / "big.py").read_text()
    assert out.render() == (
        f"Replaced big.py ({len(updated)} bytes). The file has 150 lines; lines "
        "1-100 now read:\n--- lines 1-100 ---\n"
        f"{_big_lines(updated, 1, 100)}\n--- end ---\n"
        "The rest of the file is not shown: read lines 101-150 (start_line 101, "
        "limit 50)."
    )


@pytest.mark.asyncio
async def test_replace_shows_the_first_lines_that_fit_the_cap(tree):
    (tree / "wide.py").write_text("old\n")
    out = await ReplaceFileTool(tree).acall(
        ReplaceFileInput(path="wide.py", content=_WIDE),
        call_context(ReplaceFileTool(tree)),
    )
    assert isinstance(out, ReplaceResult)
    assert (out.shown_first, out.shown_last) == (1, 39)
    assert out.render().endswith(
        "--- end ---\nThe rest of the file is not shown: read lines 40-300 "
        "(start_line 40, limit 261)."
    )
    assert f"\n{_big_lines(_WIDE, 1, 39)}\n" in out.render()


@pytest.mark.asyncio
async def test_replace_names_a_first_line_too_long_to_show(tree):
    content = "x" * 9000 + "\nb = 2\n"
    out = await ReplaceFileTool(tree).acall(
        ReplaceFileInput(path="notes.txt", content=content),
        call_context(ReplaceFileTool(tree)),
    )
    assert isinstance(out, ReplaceResult)
    assert out.excerpt is None
    assert out.render() == (
        "Replaced notes.txt (9007 bytes). The file's text is too long to show "
        "here: read line 1 (start_line 1, limit 1)."
    )


def test_replace_declares_what_edit_declares(tree):
    replace, edit = ReplaceFileTool(tree), EditFileTool(tree)
    for name in ("side_effect", "required_capability", "isolation", "path_grants"):
        assert getattr(replace, name) == getattr(edit, name), name
    assert replace.bounded_construction() == edit.bounded_construction()


def test_replace_catalog_entry_names_path_and_content_with_an_example_call(tree):
    from fairlib.modules.planning.react_planner import ReActPlanner

    registry = ToolRegistry()
    registry.register_tool(ReplaceFileTool(tree))
    planner = ReActPlanner(llm=ChatModel(ScriptedAdapter([])), tool_registry=registry)
    messages = planner._prepare_and_build_messages([], Message.user("test input"))
    system = "\n".join(m.text for m in messages if m.role == "system")
    lines = system.splitlines()
    start = next(
        i for i, line in enumerate(lines) if line.startswith("- replace_file:")
    )
    end = next(
        i for i in range(start + 1, len(lines)) if not lines[i].startswith("    ")
    )
    assert "\n".join(lines[start:end]) == (
        "- replace_file: Replace the whole text of an existing text file within "
        "the allowed directory. Fails if the file does not exist. Binary files "
        "are not replaced.\n"
        "    path (string, required): File path relative to the tool's root "
        "directory.\n"
        "    content (string, required): The file's whole new text.\n"
        '    Example call: {"tool_name": "replace_file", "tool_input": '
        '{"path": "[path]", "content": "[content]"}}'
    )
