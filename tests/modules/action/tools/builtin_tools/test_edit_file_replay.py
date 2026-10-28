# <NOT_REVIEWED>
"""Recorded refused edits replayed through the real edit tool.

fixtures/edit_replay.json holds every edit_file call that two live runs of the
write-run-fix demo on a 14B model had refused: each call's input as the model
sent it, the file as it read before the call, the lines and the indentation a
uniform shift of old_string matches there, and the file the edit should leave.
In every call old_string is the file's text with the same indentation removed
from each line, so each must now apply at that one place.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fairlib.modules.action.tools.builtin_tools.edit_file import (
    EditFileInput,
    EditFileTool,
)

_REPLAY = json.loads(
    (Path(__file__).parent / "fixtures" / "edit_replay.json").read_text(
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
    out = await EditFileTool(tmp_path).acall(EditFileInput(**call["input"]))
    assert (tmp_path / "solution.py").read_text(encoding="utf-8") == (
        _REPLAY["after"][call["run"]]
    )
    spaces = len(call["shift"])
    assert (
        f"old_string matched lines {call['first_line']}-{call['last_line']} "
        f"with {spaces} more spaces on each line; new_string was indented "
        "the same way." in out.render()
    )
