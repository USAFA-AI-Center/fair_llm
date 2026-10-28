# <NOT_REVIEWED>
"""Tests for the mutating standard file tools: write_file, edit_file and replace_file.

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
from fairlib.modules.action.tools.builtin_tools.read_file import (
    ReadFileInput,
    ReadFileTool,
)
from fairlib.modules.action.tools.builtin_tools.replace_file import (
    ReplaceFileInput,
    ReplaceFileTool,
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
    with pytest.raises(ToolInvocationError) as caught:
        await WriteFileTool(tree).acall(
            WriteFileInput(path="notes.txt", content="clobber")
        )
    assert str(caught.value) == "File 'notes.txt' already exists."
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
        EditFileInput(path="lines.py", old_string=old_string, new_string=new_string)
    )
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
        EditFileInput(path="lines.py", old_string="b = 2", new_string="b = 5")
    )
    assert out.render() == (
        "Edited lines.py (24 bytes). The edit is at line 2. The whole file now "
        "reads:\n--- lines 1-4 ---\na = 1\nb = 5\nc = 3\nd = 4\n--- end ---"
    )


@pytest.mark.asyncio
async def test_edit_of_the_last_line_of_a_file_without_a_final_newline(tree):
    (tree / "lines.py").write_text("a = 1\nb = 2")
    out = await EditFileTool(tree).acall(
        EditFileInput(path="lines.py", old_string="b = 2", new_string="b = 5")
    )
    assert out.excerpt == "a = 1\nb = 5"
    assert out.render() == (
        "Edited lines.py (11 bytes). The edit is at line 2. The whole file now "
        "reads:\n--- lines 1-2 ---\na = 1\nb = 5\n--- end ---"
    )


@pytest.mark.asyncio
async def test_edit_that_empties_the_file_says_so(tree):
    (tree / "lines.py").write_text("only\n")
    out = await EditFileTool(tree).acall(
        EditFileInput(path="lines.py", old_string="only\n", new_string="")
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
        EditFileInput(path="big.py", old_string=old_string, new_string=new_string)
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
    read = await ReadFileTool(tree).acall(ReadFileInput(path="sep.py"))
    assert read.content.split("\n")[2:4] == ["c = 3", "c = 3"]

    with pytest.raises(ToolInvocationError) as ambiguous:
        await tool.acall(
            EditFileInput(path="sep.py", old_string="c = 3", new_string="x")
        )
    assert "starting at lines 3 and 4;" in str(ambiguous.value)
    with pytest.raises(ToolInvocationError) as unchanged:
        await tool.acall(
            EditFileInput(path="sep.py", old_string="d = 4", new_string="d = 4")
        )
    assert "line 5 of 'sep.py' already reads so." in str(unchanged.value)

    out = await tool.acall(
        EditFileInput(path="sep.py", old_string="d = 4", new_string="d = 0")
    )
    assert (out.edited_first, out.edited_last) == (5, 5)
    assert (out.shown_first, out.shown_last, out.total_lines) == (1, 5, 5)
    assert out.excerpt == text.replace("d = 4", "d = 0").removesuffix("\n")
    again = await ReadFileTool(tree).acall(
        ReadFileInput(path="sep.py", start_line=out.edited_first, limit=1)
    )
    assert again.content == "d = 0"
    assert again.total_lines == out.total_lines


@pytest.mark.asyncio
async def test_a_shift_note_numbers_lines_as_read_file_does(tree):
    (tree / "sep.py").write_text("x = 0\x0cdef f():\n    a = 1\n    b = 2\n")
    out = await EditFileTool(tree).acall(
        EditFileInput(path="sep.py", old_string="a = 1\nb = 2\n", new_string="a = 3\n")
    )
    assert out.note.startswith("old_string matched lines 3-4 with 4 more spaces")
    assert (out.edited_first, out.edited_last) == (3, 3)


@pytest.mark.asyncio
async def test_edit_reads_the_file_once(tree, monkeypatch):
    """The excerpt comes from the text the edit already holds."""
    reads = []
    real_read_text = Path.read_text

    def counting_read_text(self, *args, **kwargs):
        reads.append(self.name)
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting_read_text)
    await EditFileTool(tree).acall(
        EditFileInput(path="notes.txt", old_string="world", new_string="there")
    )
    assert reads == ["notes.txt"]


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
    assert "No line of the file resembles a line of old_string." in text
    assert "--- " not in text


@pytest.mark.asyncio
async def test_edit_not_found_hint_picks_the_first_of_equal_matches(tree):
    (tree / "same.py").write_text("total = 1\nother = 2\ntotal = 1\n")
    with pytest.raises(ToolInvocationError) as caught:
        await EditFileTool(tree).acall(
            EditFileInput(path="same.py", old_string="totl = 1", new_string="x")
        )
    assert "The closest text in the file is at line 1;" in str(caught.value)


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


# edit_file: old_string with the file's indentation removed.
async def _edited(tree: Path, text: str, old_string: str, new_string: str) -> str:
    """The rendered result of an edit of a file holding text, and the file after it."""
    (tree / "code.py").write_text(text)
    out = await EditFileTool(tree).acall(
        EditFileInput(path="code.py", old_string=old_string, new_string=new_string)
    )
    return out.render()


async def _refused_edit(tree: Path, text: str, old_string: str, new_string: str) -> str:
    """The text of a refused edit of a file holding text; the file is unchanged."""
    (tree / "code.py").write_text(text)
    with pytest.raises(ToolInvocationError) as caught:
        await EditFileTool(tree).acall(
            EditFileInput(path="code.py", old_string=old_string, new_string=new_string)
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
            EditFileInput(path="code.py", old_string=old_string, new_string=old_string)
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
            EditFileInput(path="config.ini", old_string="level", new_string="x")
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
            )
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


# --- replace_file ----------------------------------------------------------
@pytest.mark.asyncio
async def test_replace_rewrites_an_existing_file_and_shows_it(tree):
    out = await ReplaceFileTool(tree).acall(
        ReplaceFileInput(path="notes.txt", content="a = 1\nb = 2\n")
    )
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
        ReplaceFileInput(path="notes.txt", content="new text\n")
    )
    assert (tree / "notes.txt").stat().st_ino == before


@pytest.mark.asyncio
async def test_replace_with_empty_content_says_the_file_is_empty(tree):
    out = await ReplaceFileTool(tree).acall(
        ReplaceFileInput(path="notes.txt", content="")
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
            "root directory '{root}': a file directly inside it is 'notes.txt', "
            "not '{root}/notes.txt'.",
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
    tree, path, content, max_bytes, message
):
    (tree / "adir").mkdir()
    before = _snapshot(tree.parent)
    with pytest.raises(ToolInvocationError) as caught:
        await ReplaceFileTool(tree, max_bytes=max_bytes).acall(
            ReplaceFileInput(path=path, content=content)
        )
    if message is not None:
        assert str(caught.value) == message.format(root=tree.name)
    assert caught.value.tool_name == "replace_file"
    assert _snapshot(tree.parent) == before


@pytest.mark.asyncio
async def test_replace_of_a_long_file_shows_its_first_100_lines(tree):
    (tree / "big.py").write_text("old\n")
    out = await ReplaceFileTool(tree).acall(
        ReplaceFileInput(path="big.py", content=_BIG[: _BIG.index("line 151\n")])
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
        ReplaceFileInput(path="wide.py", content=_WIDE)
    )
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
        ReplaceFileInput(path="notes.txt", content=content)
    )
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
    planner = ReActPlanner(llm=None, tool_registry=registry)
    messages = planner._prepare_and_build_messages([], "test input")
    system = "\n".join(m.content for m in messages if m.role == "system")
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
