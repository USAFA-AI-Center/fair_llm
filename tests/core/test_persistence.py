"""The persisted-file write rule: atomic replacement, kept modes, no torn files."""

from __future__ import annotations

import json
import math
import os
import stat
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pytest

from fairlib.core.checkpoint import AgentCheckpoint
from fairlib.core.errors import ConfigurationError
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


# Persisted data is strict JSON data: refused with the key path, never coerced.


class _OtherKey(str):
    """A str key that a dict keeps apart from an equal plain str."""

    __hash__ = object.__hash__

    def __eq__(self, other: object) -> bool:
        return self is other


@dataclass
class _Point:
    x: int


def _nested_dicts(levels: int) -> dict:
    value: dict = {}
    for _ in range(levels - 1):
        value = {"k": value}
    return value


def _trace(**metadata: object) -> AgentRunTrace:
    return AgentRunTrace(
        run_id="r1",
        status="completed",
        started_at="2026-01-01T00:00:00+00:00",
        ended_at="2026-01-01T00:00:01+00:00",
        input="go",
        metadata=dict(metadata),
    )


@pytest.mark.parametrize(
    "value",
    [datetime(2026, 1, 1, tzinfo=timezone.utc), float("nan"), {1: "x"}, (1, 2)],
    ids=["datetime", "nan", "int-key", "tuple"],
)
def test_a_session_save_refuses_non_json_metadata_naming_the_key_path(
    tmp_path: Path, value: object
) -> None:
    store = JsonSessionStore(tmp_path)
    with pytest.raises(ConfigurationError, match=r"\$\.metadata\.bad"):
        store.save("s1", [], metadata={"bad": value})
    assert not store.exists("s1")


def test_a_checkpoint_save_refuses_nan_metadata(tmp_path: Path) -> None:
    target = tmp_path / "checkpoint.json"
    with pytest.raises(ConfigurationError, match=r"\$\.metadata\.n"):
        AgentCheckpoint(history_length=1, metadata={"n": float("nan")}).save(target)
    assert not target.exists()


def test_the_queue_refuses_a_tuple_payload_naming_the_key(tmp_path: Path) -> None:
    from fairlib.modules.orchestration.queue import FileWorkQueue

    queue = FileWorkQueue(tmp_path / "q")
    with pytest.raises(ConfigurationError, match=r"\$\.pair"):
        queue.enqueue({"pair": (1, 2)}, job_id="j1")
    assert queue.list_jobs() == []


@pytest.mark.parametrize(
    "value",
    [datetime(2026, 1, 1, tzinfo=timezone.utc), float("inf")],
    ids=["datetime", "infinity"],
)
def test_a_trace_save_refuses_non_json_metadata(tmp_path: Path, value: object) -> None:
    target = tmp_path / "trace.json"
    with pytest.raises(ConfigurationError, match=r"\$\.metadata\.bad"):
        _trace(bad=value).save(target)
    assert not target.exists()


def test_a_lone_surrogate_in_a_stored_turn_is_refused(tmp_path: Path) -> None:
    store = JsonSessionStore(tmp_path)
    with pytest.raises(ConfigurationError, match=r"\$\.messages\[0\]\.content"):
        store.save("s1", [Message(role="assistant", content="cut \ud800 here")])
    assert not store.exists("s1")


def test_two_keys_with_the_same_text_are_refused(tmp_path: Path) -> None:
    store = JsonSessionStore(tmp_path)
    metadata = {"a": 1, _OtherKey("a"): 2}
    assert len(metadata) == 2
    with pytest.raises(ConfigurationError, match="same text"):
        store.save("s1", [], metadata=metadata)
    assert not store.exists("s1")


def test_a_dataclass_in_session_or_checkpoint_metadata_is_refused(
    tmp_path: Path,
) -> None:
    store = JsonSessionStore(tmp_path)
    with pytest.raises(ConfigurationError, match=r"\$\.metadata\.p"):
        store.save("s1", [], metadata={"p": _Point(1)})
    with pytest.raises(ConfigurationError, match=r"\$\.metadata\.p"):
        AgentCheckpoint(history_length=1, metadata={"p": _Point(1)}).save(
            tmp_path / "checkpoint.json"
        )


def test_nesting_past_the_depth_cap_is_refused_and_at_the_cap_reads_back(
    tmp_path: Path,
) -> None:
    from fairlib.core.json_utils import MAX_JSON_DEPTH

    store = JsonSessionStore(tmp_path)
    # The session document is level 1 and its metadata level 2.
    at_cap = _nested_dicts(MAX_JSON_DEPTH - 1)
    store.save("s1", [], metadata={"k": at_cap["k"]})
    assert store.load("s1").metadata == {"k": at_cap["k"]}

    with pytest.raises(ConfigurationError, match="deeper than"):
        store.save("s2", [], metadata={"k": _nested_dicts(MAX_JSON_DEPTH)})
    assert not store.exists("s2")


def test_a_session_holding_nan_loads_and_its_next_save_refuses_it(
    tmp_path: Path,
) -> None:
    store = JsonSessionStore(tmp_path)
    store.save("s1", [Message(role="user", content="hi")], metadata={"score": 1.5})
    path = tmp_path / "s1.json"
    path.write_text(
        path.read_text(encoding="utf-8").replace("1.5", "NaN"), encoding="utf-8"
    )

    record = store.load("s1")
    assert math.isnan(record.metadata["score"])
    with pytest.raises(ConfigurationError, match=r"\$\.metadata\.score"):
        store.save("s1", record.messages, metadata=record.metadata)
    assert "NaN" in path.read_text(encoding="utf-8")


def test_a_checkpoint_holding_nan_loads_and_its_next_save_refuses_it(
    tmp_path: Path,
) -> None:
    target = tmp_path / "checkpoint.json"
    target.write_text(
        json.dumps(
            {
                "version": 1,
                "history_length": 2,
                "checkpoint_id": "c1",
                "created_at": "2026-01-01T00:00:00+00:00",
                "metadata": {"score": float("nan")},
            }
        ),
        encoding="utf-8",
    )

    loaded = AgentCheckpoint.load(target)
    assert math.isnan(loaded.metadata["score"])
    with pytest.raises(ConfigurationError, match=r"\$\.metadata\.score"):
        loaded.save(tmp_path / "again.json")


def test_reading_a_document_that_is_not_utf8_names_the_file(tmp_path: Path) -> None:
    from fairlib.core.persistence import read_json_document

    target = tmp_path / "s1.json"
    target.write_bytes(b'{"session_id": "s1\xff"}')
    with pytest.raises(ConfigurationError, match="s1.json"):
        read_json_document(target, what="Session file")


def test_a_stored_turn_whose_tool_call_holds_a_list_saves_and_loads(
    tmp_path: Path,
) -> None:
    store = JsonSessionStore(tmp_path)
    turn = Message(
        role="assistant",
        content="",
        tool_calls=[{"name": "t", "arguments": {"xs": [1, {"y": [2]}]}}],
    )
    store.save("s1", [turn])
    assert store.load("s1").messages == (turn,)
