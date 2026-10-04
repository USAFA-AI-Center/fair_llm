"""The persisted-file write rule: atomic replacement, kept modes, no torn files."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from fairlib.core.checkpoint import AgentCheckpoint
from fairlib.core.message import Message
from fairlib.core.persistence import write_text_atomic
from fairlib.core.session import JsonSessionStore
from fairlib.core.trace import AgentRunTrace
from tests.core.torn_writes import torn_writes


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


def _temps(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir() if p.name.endswith(".tmp"))


@pytest.fixture
def umask_022():
    previous = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(previous)


def test_a_symlink_at_the_target_is_replaced_and_the_file_it_names_is_untouched(
    tmp_path: Path,
) -> None:
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text("original", encoding="utf-8")
    target = tmp_path / "state.json"
    target.symlink_to(elsewhere)

    write_text_atomic(target, '{"new": true}')

    assert not target.is_symlink()
    assert target.read_text(encoding="utf-8") == '{"new": true}'
    assert elsewhere.read_text(encoding="utf-8") == "original"


def test_a_failed_write_removes_its_temp_and_keeps_the_previous_file(
    tmp_path: Path,
) -> None:
    target = tmp_path / "state.json"
    write_text_atomic(target, '{"v": 1}')

    with torn_writes(), pytest.raises(OSError):
        write_text_atomic(target, '{"v": 2}')

    assert target.read_text(encoding="utf-8") == '{"v": 1}'
    assert _temps(tmp_path) == []


def test_the_directory_is_fsynced_after_the_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced: list[bool] = []
    real_fsync = os.fsync

    def recording_fsync(fd: int) -> None:
        synced.append(stat.S_ISDIR(os.fstat(fd).st_mode))
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", recording_fsync)
    write_text_atomic(tmp_path / "state.json", "{}")

    assert synced == [False, True]


def test_a_new_file_takes_the_given_mode_under_the_umask(
    tmp_path: Path, umask_022: None
) -> None:
    private = write_text_atomic(tmp_path / "private.json", "{}")
    shared = write_text_atomic(tmp_path / "shared.json", "{}", mode=0o666)

    assert _mode(private) == 0o600
    assert _mode(shared) == 0o644


def test_a_session_save_that_fails_mid_write_leaves_the_previous_file(
    tmp_path: Path,
) -> None:
    store = JsonSessionStore(tmp_path)
    store.save("s1", [Message(role="user", content="first")])

    with torn_writes(), pytest.raises(OSError):
        store.save("s1", [Message(role="user", content="second " * 200)])

    assert [m.content for m in store.load("s1").messages] == ["first"]
    assert _temps(tmp_path) == []


def test_a_checkpoint_save_that_fails_mid_write_leaves_the_previous_file(
    tmp_path: Path,
) -> None:
    target = tmp_path / "checkpoint.json"
    AgentCheckpoint(history_length=1).save(target)

    with torn_writes(), pytest.raises(OSError):
        AgentCheckpoint(history_length=2, metadata={"note": "x" * 400}).save(target)

    assert AgentCheckpoint.load(target).history_length == 1
    assert _temps(tmp_path) == []


def test_a_trace_save_that_fails_mid_write_leaves_the_previous_file(
    tmp_path: Path,
) -> None:
    def trace(output: str) -> AgentRunTrace:
        return AgentRunTrace(
            run_id="r1",
            status="completed",
            started_at="2026-01-01T00:00:00+00:00",
            ended_at="2026-01-01T00:00:01+00:00",
            input="go",
            output=output,
        )

    target = tmp_path / "trace.json"
    trace("first").save(target)

    with torn_writes(), pytest.raises(OSError):
        trace("second " * 200).save(target)

    assert json.loads(target.read_text(encoding="utf-8"))["output"] == "first"
    assert _temps(tmp_path) == []


def test_a_rewritten_session_file_keeps_its_mode(tmp_path: Path) -> None:
    store = JsonSessionStore(tmp_path)
    store.save("s1", [Message(role="user", content="first")])
    path = tmp_path / "s1.json"
    os.chmod(path, 0o640)

    store.save("s1", [Message(role="user", content="second")])

    assert _mode(path) == 0o640
