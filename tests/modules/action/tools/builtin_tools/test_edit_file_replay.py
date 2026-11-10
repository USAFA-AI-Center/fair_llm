# <NOT_REVIEWED>
# tests/modules/action/tools/builtin_tools/test_edit_file_replay.py
"""Recorded refused edits replayed through the real edit tool.

fixtures/edit_replay.json holds every edit_file call that two live runs of the
write-run-fix demo on a 14B model had refused: each call's input as the model
sent it, the file as it read before the call, the lines and the indentation a
uniform shift of old_string matches there, and the file the edit should leave.
In every call old_string is the file's text with the same indentation removed
from each line, so each must now apply at that one place.

fixtures/edit_rules_replay.json holds recorded calls, from the same demo's
runs, that the anchor, enclosing-line and escape rules decide: each call's
input and the file before it, and for an applied call the file after it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fairlib.core.errors import ToolInvocationError
from fairlib.modules.action.tools.builtin_tools.edit_file import (
    EditFileInput,
    EditFileTool,
)
from tests.tool_context import call_context

_REPLAY = json.loads(
    (Path(__file__).parent / "fixtures" / "edit_replay.json").read_text(
        encoding="utf-8"
    )
)
_RULES = json.loads(
    (Path(__file__).parent / "fixtures" / "edit_rules_replay.json").read_text(
        encoding="utf-8"
    )
)


def test_the_replay_holds_every_recorded_refused_call():
    assert len(_REPLAY["calls"]) == 27
    assert {call["run"] for call in _REPLAY["calls"]} == {"run_a_14b", "run_b_14b"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call",
    _REPLAY["calls"],
    ids=[f"{call['run']}-step{call['step']}" for call in _REPLAY["calls"]],
)
async def test_a_recorded_refused_call_applies_at_its_shifted_place(tmp_path, call):
    before = _REPLAY["before"][call["run"]]
    (tmp_path / "solution.py").write_text(before, encoding="utf-8")
    out = await EditFileTool(tmp_path).acall(
        EditFileInput(**call["input"]), call_context(EditFileTool(tmp_path))
    )
    assert (tmp_path / "solution.py").read_text(encoding="utf-8") == (
        _REPLAY["after"][call["run"]]
    )
    spaces = len(call["shift"])
    assert (
        f"old_string matched lines {call['first_line']}-{call['last_line']} "
        f"with {spaces} more spaces on each line; new_string was indented "
        "the same way." in out.render()
    )


async def _recorded_refusal(tmp_path: Path, name: str) -> str:
    """The refusal of the recorded call name; the file is left as it was."""
    call = _RULES[name]
    (tmp_path / "solution.py").write_text(call["before"], encoding="utf-8")
    with pytest.raises(ToolInvocationError) as caught:
        await EditFileTool(tmp_path).acall(
            EditFileInput(**call["input"]), call_context(EditFileTool(tmp_path))
        )
    assert (tmp_path / "solution.py").read_text(encoding="utf-8") == call["before"]
    return str(caught.value)


async def _recorded_edit(tmp_path: Path, name: str) -> str:
    """The rendered result of the recorded call name, which leaves its recorded file."""
    call = _RULES[name]
    (tmp_path / "solution.py").write_text(call["before"], encoding="utf-8")
    out = await EditFileTool(tmp_path).acall(
        EditFileInput(**call["input"]), call_context(EditFileTool(tmp_path))
    )
    assert (tmp_path / "solution.py").read_text(encoding="utf-8") == call["after"]
    return out.render()


_AFTER_INDENTATION = (
    "old_string starts after the indentation that begins line {line} of "
    "'solution.py': {indentation}. new_string's {lines} not start with that "
    "indentation, so as written {them} would sit outside line {line}'s "
    "indentation. "
)
_PARTIAL_INDENTATION = (
    "old_string starts after {before} of the indentation that begins line "
    "{line} of 'solution.py', which is 12 spaces. new_string's {lines} not "
    "start with that indentation, so as written {them} would sit outside line "
    "{line}'s indentation. "
)
_INDENTED_AGAIN = (
    "old_string starts after the indentation that begins line {line} of "
    "'solution.py': {indentation}. new_string's line 1 starts with "
    "{first} where old_string starts with no indentation, so as written "
    "it would begin with {doubled} where line {line} begins with {indentation}. "
)


def _anchor_tail(name: str, line: int) -> str:
    """How an anchor refusal of the recorded call name ends: the line start named, then the line shown last."""
    shown = _RULES[name]["before"].splitlines()[line - 1]
    return (
        f"An old_string that starts at the beginning of line {line}, with its "
        f"indentation, places new_string's lines exactly as written. Line {line} "
        f"reads:\n--- line {line} ---\n{shown}\n--- end ---"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "line", "lines", "them"),
    [
        ("final_27_s10", 5, "lines 2-5 do", "they"),
        ("cand_02_s10", 9, "line 3 does", "it"),
        ("final_32_s1", 3, "line 3 does", "it"),
    ],
    ids=["relative", "relative-if", "whole-module"],
)
async def test_a_recorded_one_line_anchor_after_indentation_is_refused(
    tmp_path, name, line, lines, them
):
    refusal = await _recorded_refusal(tmp_path, name)
    assert refusal == _AFTER_INDENTATION.format(
        line=line, indentation="4 spaces", lines=lines, them=them
    ) + _anchor_tail(name, line)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "line", "indentation", "first", "doubled"),
    [
        ("step3_run_17_s8", 7, "4 spaces", "4 spaces", "8 spaces"),
        ("step3_run_03_s4", 19, "4 spaces", "4 spaces", "8 spaces"),
        ("step3_run_07_s18", 33, "4 spaces", "4 spaces", "8 spaces"),
        ("step3_run_09_s16", 22, "4 spaces", "4 spaces", "8 spaces"),
        ("step3_run_10_s19", 33, "8 spaces", "8 spaces", "16 spaces"),
        ("step3_run_18_s19", 13, "12 spaces", "4 spaces", "16 spaces"),
    ],
    ids=[
        "run_17_s8",
        "run_03_s4",
        "run_07_s18",
        "run_09_s16",
        "run_10_s19",
        "run_18_s19",
    ],
)
async def test_a_recorded_anchor_whose_first_line_takes_the_indentation_again_is_refused(
    tmp_path, name, line, indentation, first, doubled
):
    """old_string starts after the indentation and new_string's first line starts with whitespace too."""
    refusal = await _recorded_refusal(tmp_path, name)
    assert refusal == _INDENTED_AGAIN.format(
        line=line, indentation=indentation, first=first, doubled=doubled
    ) + _anchor_tail(name, line)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "line", "before", "lines", "them"),
    [
        ("step3_run_04_s4", 13, "8 spaces", "lines 2-8 do", "they"),
        ("step3_run_05_s18", 19, "4 spaces", "line 2 does", "it"),
    ],
    ids=["run_04_s4", "run_05_s18"],
)
async def test_a_recorded_anchor_holding_part_of_the_indentation_is_measured_against_the_line(
    tmp_path, name, line, before, lines, them
):
    """Line 13 and line 19 begin with 12 spaces; new_string's later lines must start with all of them."""
    refusal = await _recorded_refusal(tmp_path, name)
    assert refusal == _PARTIAL_INDENTATION.format(
        before=before, line=line, lines=lines, them=them
    ) + _anchor_tail(name, line)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "line", "indentation", "first", "doubled"),
    [
        ("final_27_s18", 6, "4 spaces", "4 spaces", "8 spaces"),
        ("step3c_run_04_s5", 13, "12 spaces", "12 spaces", "24 spaces"),
        ("step3c_run_04_s6", 13, "24 spaces", "12 spaces", "36 spaces"),
        ("step3c_run_18_s11", 13, "12 spaces", "12 spaces", "24 spaces"),
    ],
    ids=["final_27_s18", "run_04_s5", "run_04_s6", "run_18_s11"],
)
async def test_a_recorded_one_line_new_string_that_takes_the_indentation_again_is_refused(
    tmp_path, name, line, indentation, first, doubled
):
    """new_string has no line break and starts with whitespace where old_string starts with none."""
    refusal = await _recorded_refusal(tmp_path, name)
    assert refusal == _INDENTED_AGAIN.format(
        line=line, indentation=indentation, first=first, doubled=doubled
    ) + _anchor_tail(name, line)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "line"),
    [("final_27_s19", 6), ("step0_run_03_s12", 18)],
    ids=["final_27_s19", "run_03_s12"],
)
async def test_a_recorded_one_line_new_string_that_drops_part_of_the_indentation_is_refused(
    tmp_path, name, line
):
    """old_string holds 4 of the line's 8 spaces, and new_string starts with none."""
    refusal = await _recorded_refusal(tmp_path, name)
    assert refusal == (
        f"old_string starts after 4 spaces of the indentation that begins line {line} "
        "of 'solution.py', which is 8 spaces. new_string's line 1 starts with no "
        "indentation where old_string starts with 4 spaces, so as written it "
        f"would begin with 4 spaces where line {line} begins with 8 spaces. "
    ) + _anchor_tail(name, line)


@pytest.mark.asyncio
async def test_a_recorded_old_string_that_lacks_only_the_last_line_end_is_named(
    tmp_path,
):
    """old_string equals the file's last line but for a line break the file does not end with."""
    refusal = await _recorded_refusal(tmp_path, "step3c_run_19_s10")
    assert refusal == (
        "old_string was not found in 'solution.py'. old_string ends with a line "
        "break, and line 18 is the file's last line, which has none. The file's "
        "text there reads exactly:\n--- line 18 ---\n    return total\n--- end ---\n"
        "Copy old_string from that text."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "matched", "line"),
    [("final_37_s4", "lines 2-11", 1), ("cand_01_s13", "lines 6-19", 3)],
    ids=["final_37_s4", "cand_01_s13"],
)
async def test_a_recorded_shift_that_retypes_its_def_is_refused(
    tmp_path, name, matched, line
):
    refusal = await _recorded_refusal(tmp_path, name)
    assert refusal == (
        f"old_string matches {matched} of 'solution.py' with 4 more spaces on "
        f"each line, inside the block that line {line} opens:\n"
        f"--- line {line} ---\ndef parse_duration(text):\n--- end ---\n"
        "new_string holds that line, so the edit, which indents new_string the "
        "same way, would put a second copy of it inside that block. An "
        f"old_string that starts at line {line} replaces that line too."
    )


@pytest.mark.asyncio
async def test_a_recorded_shift_whose_old_string_holds_the_def_too_applies(tmp_path):
    """old_string and new_string each hold the enclosing def once."""
    rendered = await _recorded_edit(tmp_path, "cand_01_s17")
    assert "old_string matched lines 6-26 with 4 more spaces on each line;" in (
        rendered
    )


@pytest.mark.asyncio
async def test_a_recorded_relative_first_line_with_absolute_later_lines_applies(
    tmp_path,
):
    """A known limit: no enclosing line is re-typed, so the whole new_string shifts."""
    rendered = await _recorded_edit(tmp_path, "step0_run_02_s8")
    assert "old_string matched lines 21-22 with 4 more spaces on each line;" in (
        rendered
    )


_TWO_BACKSLASHES = (
    "old_string's line {old} holds two backslashes where the file's line 3 holds one."
)
_INDENTATION_TOO = " Its indentation or spacing differs from the file's there too."
_LINE_BREAKS = (
    "old_string's line 1 holds a backslash and an n where the file has a line "
    "break, 9 times, and two backslashes where the file's line 3 holds one; "
    "read with line breaks there, it is the file's lines 2-11. new_string holds "
    "a backslash and an n, 18 times, and no line break. new_string holds two "
    "backslashes at its line 1."
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "hint"),
    [
        ("final_25_s1", _TWO_BACKSLASHES.format(old=5)),
        ("final_26_s1", _TWO_BACKSLASHES.format(old=2) + _INDENTATION_TOO),
        ("final_26_s2", _TWO_BACKSLASHES.format(old=2)),
        ("final_26_s3", _LINE_BREAKS),
        ("final_34_s1", _TWO_BACKSLASHES.format(old=5)),
        ("final_40_s1", _TWO_BACKSLASHES.format(old=2) + _INDENTATION_TOO),
        ("final_40_s2", _LINE_BREAKS),
        (
            "final_40_s7",
            "old_string's line 1 holds a backslash and an n where the file has a "
            "line break; read with line breaks there, it is the file's lines "
            "9-10." + _INDENTATION_TOO + " new_string holds a backslash and an n "
            "and no line break.",
        ),
    ],
    ids=[
        "final_25_s1",
        "final_26_s1",
        "final_26_s2",
        "final_26_s3",
        "final_34_s1",
        "final_40_s1",
        "final_40_s2",
        "final_40_s7",
    ],
)
async def test_a_recorded_over_escaped_old_string_is_named_in_the_hint(
    tmp_path, name, hint
):
    refusal = await _recorded_refusal(tmp_path, name)
    assert refusal.startswith(f"old_string was not found in 'solution.py'. {hint} ")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name",
    ["cand_01_s14", "cand_01_s15", "cand_01_s16", "cand_01_s18", "cand_01_s19"],
)
async def test_a_recorded_old_string_whose_two_backslashes_the_file_holds_gets_no_escape_hint(
    tmp_path, name
):
    refusal = await _recorded_refusal(tmp_path, name)
    assert "backslash" not in refusal
