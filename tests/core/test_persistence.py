# <NOT_REVIEWED>
"""The persisted-file write rule: atomic replacement, kept modes, no torn files."""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import math
import os
import stat
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

import fairlib.core.persistence as persistence_module
from fairlib.core.budget import CostBudget, CostRates
from fairlib.core.checkpoint import AgentCheckpoint
from fairlib.core.errors import ConfigurationError, DayLedgerBusyError
from fairlib.core.file_cost_ledger import FileCostLedger
from fairlib.core.message import Message, ToolCallBlock
from fairlib.core.persistence import (
    checked_storage_id,
    fsync_directory,
    is_storage_id,
    plain_containers,
    read_only_containers,
    write_text_atomic,
)
from fairlib.core.session import JsonSessionStore
from fairlib.core.trace import AgentRunTrace
from fairlib.modules.orchestration.queue import FileWorkQueue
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
    store.save("s1", [Message.user("first")])

    with torn_writes(), pytest.raises(OSError):
        store.save("s1", [Message.user("second " * 200)])

    assert [m.text for m in store.load("s1").messages] == ["first"]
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
    asyncio.run(trace("first").save(target))

    with torn_writes(), pytest.raises(OSError):
        asyncio.run(trace("second " * 200).save(target))

    assert json.loads(target.read_text(encoding="utf-8"))["output"] == "first"
    assert _temps(tmp_path) == []


def test_a_rewritten_session_file_keeps_its_mode(tmp_path: Path) -> None:
    store = JsonSessionStore(tmp_path)
    store.save("s1", [Message.user("first")])
    path = tmp_path / "s1.json"
    os.chmod(path, 0o640)

    store.save("s1", [Message.user("second")])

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


@pytest.mark.asyncio
async def test_the_queue_refuses_a_tuple_payload_naming_the_key(tmp_path: Path) -> None:
    from fairlib.modules.orchestration.queue import FileWorkQueue

    queue = FileWorkQueue(tmp_path / "q")
    with pytest.raises(ConfigurationError, match=r"\$\.pair"):
        await queue.enqueue({"pair": (1, 2)}, job_id="j1")
    assert await queue.list_jobs() == []


@pytest.mark.parametrize(
    "value",
    [datetime(2026, 1, 1, tzinfo=timezone.utc), float("inf")],
    ids=["datetime", "infinity"],
)
def test_a_trace_save_refuses_non_json_metadata(tmp_path: Path, value: object) -> None:
    target = tmp_path / "trace.json"
    with pytest.raises(ConfigurationError, match=r"\$\.metadata\.bad"):
        asyncio.run(_trace(bad=value).save(target))
    assert not target.exists()


def test_a_lone_surrogate_in_a_stored_turn_is_refused(tmp_path: Path) -> None:
    store = JsonSessionStore(tmp_path)
    with pytest.raises(ConfigurationError, match=r"\$\.messages\[0\]\.content"):
        store.save("s1", [Message.assistant("cut \ud800 here")])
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
    store.save("s1", [Message.user("hi")], metadata={"score": 1.5})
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
        content=(ToolCallBlock("c1", "t", {"xs": [1, {"y": [2]}]}),),
    )
    store.save("s1", [turn])
    assert store.load("s1").messages == (turn,)


def test_a_symlink_to_a_shared_file_is_replaced_by_a_file_of_the_new_file_mode(
    tmp_path: Path, umask_022: None
) -> None:
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text("original", encoding="utf-8")
    os.chmod(elsewhere, 0o666)
    target = tmp_path / "state.json"
    target.symlink_to(elsewhere)

    write_text_atomic(target, '{"new": true}')

    assert not target.is_symlink()
    assert _mode(target) == 0o600
    assert _mode(elsewhere) == 0o666


def test_the_temp_file_holds_the_kept_mode_before_any_data_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, umask_022: None
) -> None:
    target = tmp_path / "mapping.json"
    target.write_text("old", encoding="utf-8")
    os.chmod(target, 0o600)
    modes_at_write: list[int] = []
    real_fdopen = os.fdopen

    class _RecordingHandle:
        def __init__(self, handle: Any) -> None:
            self._handle = handle

        def write(self, data: bytes) -> int:
            modes_at_write.append(stat.S_IMODE(os.fstat(self.fileno()).st_mode))
            return self._handle.write(data)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._handle, name)

        def __enter__(self) -> "_RecordingHandle":
            return self

        def __exit__(self, *exc_info: object) -> None:
            self._handle.close()

    def recording_fdopen(fd: int, *args: Any, **kwargs: Any) -> Any:
        return _RecordingHandle(real_fdopen(fd, *args, **kwargs))

    monkeypatch.setattr(os, "fdopen", recording_fdopen)
    write_text_atomic(target, "secret document text", mode=0o666)

    assert modes_at_write == [0o600]
    assert _mode(target) == 0o600


def test_a_failed_temp_cleanup_does_not_hide_the_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "state.json"
    write_text_atomic(target, '{"v": 1}')

    def refusing_unlink(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "unlink", refusing_unlink)
    with torn_writes(), pytest.raises(OSError) as raised:
        write_text_atomic(target, '{"v": 2}')

    assert not isinstance(raised.value, PermissionError)
    assert "No space left" in str(raised.value)


@pytest.mark.parametrize(
    ("value", "inside"),
    [
        ("job-1", True),
        ("a.b_c", True),
        (".hidden", False),
        ("a/b", False),
        ("x" * 129, False),
        ("", False),
        (5, False),
    ],
)
def test_is_storage_id_answers_what_checked_storage_id_accepts(
    value: object, inside: bool
) -> None:
    assert is_storage_id(value) is inside
    if inside:
        assert checked_storage_id(value, what="id") == value
    else:
        with pytest.raises(ConfigurationError):
            checked_storage_id(value, what="id")


@pytest.mark.asyncio
async def test_a_queue_job_write_that_fails_mid_write_leaves_the_previous_file(
    tmp_path: Path,
) -> None:
    queue = FileWorkQueue(tmp_path / "queue")
    await queue.enqueue({"n": 1}, job_id="j1")
    claimed = await queue.claim(worker_id="w")
    assert claimed is not None and claimed.lease_token is not None
    path = tmp_path / "queue" / "claimed" / "j1.json"
    pending = tmp_path / "queue" / "pending" / "j1.json"
    before = path.read_bytes()

    with torn_writes(), pytest.raises(OSError):
        await queue.release(
            "j1", worker_id="w", lease_token=claimed.lease_token, error="x" * 400
        )

    assert path.read_bytes() == before
    assert not pending.exists()
    assert _temps(path.parent) == [] and _temps(pending.parent) == []


def test_a_budget_ledger_write_that_fails_mid_write_leaves_the_previous_file(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "ledger.json"
    budget = CostBudget(
        day_usd_ceiling=100.0,
        pricing=CostRates(usd_per_prompt_token=0.01),
        ledger=FileCostLedger(ledger),
    )
    asyncio.run(budget.reserve_before_call(1.0))
    before = ledger.read_bytes()

    with torn_writes(), pytest.raises(DayLedgerBusyError):
        asyncio.run(budget.reserve_before_call(2.0))

    assert ledger.read_bytes() == before
    assert json.loads(before)
    assert _temps(tmp_path) == []


def test_sync_directory_false_leaves_the_directory_fsync_to_the_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced: list[bool] = []
    real_fsync = os.fsync

    def recording_fsync(fd: int) -> None:
        synced.append(stat.S_ISDIR(os.fstat(fd).st_mode))
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", recording_fsync)
    write_text_atomic(tmp_path / "state.json", "{}", sync_directory=False)

    assert synced == [False]
    assert (tmp_path / "state.json").read_text(encoding="utf-8") == "{}"


def test_fsync_directory_warns_once_per_directory_when_the_sync_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(persistence_module, "_UNSYNCED_DIRECTORIES", set())
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()

    def failing(fd: int) -> None:
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(persistence_module.os, "fsync", failing)
    with caplog.at_level(logging.WARNING, logger="fairlib.core.persistence"):
        fsync_directory(first)
        fsync_directory(first)
        fsync_directory(second)

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2
    assert "first" in warnings[0] and "second" in warnings[1]


def test_fsync_directory_is_silent_where_the_platform_cannot_sync_a_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(persistence_module, "_UNSYNCED_DIRECTORIES", set())

    def unsupported(fd: int) -> None:
        raise OSError(errno.EINVAL, "Invalid argument")

    monkeypatch.setattr(persistence_module.os, "fsync", unsupported)
    with caplog.at_level(logging.WARNING, logger="fairlib.core.persistence"):
        fsync_directory(tmp_path)

    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []


def test_the_document_size_cap_is_off_by_default(tmp_path: Path) -> None:
    from fairlib.core.config import settings
    from fairlib.core.persistence import read_json_document

    assert settings.limits.persistence.max_document_bytes == 0
    target = tmp_path / "big.json"
    target.write_text(json.dumps({"k": "x" * 200_000}), encoding="utf-8")
    assert len(read_json_document(target, what="Session file")["k"]) == 200_000


def test_a_document_past_the_cap_is_refused_after_at_most_one_byte_past_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fairlib.core.config import settings_overlay
    from fairlib.core.persistence import read_json_document

    real_read = os.read
    taken: list[int] = []

    def counting_read(fd: int, size: int) -> bytes:
        chunk = real_read(fd, size)
        taken.append(len(chunk))
        return chunk

    over = tmp_path / "over.json"
    over.write_text(json.dumps({"k": "x" * 10_000}), encoding="utf-8")
    fits = tmp_path / "fits.json"
    fits.write_text(json.dumps({"k": "x" * 50}), encoding="utf-8")
    assert fits.stat().st_size <= 64
    monkeypatch.setattr(persistence_module.os, "read", counting_read)
    with settings_overlay({"limits.persistence.max_document_bytes": 64}):
        with pytest.raises(ConfigurationError) as caught:
            read_json_document(over, what="Session file")
        assert sum(taken) <= 65
        assert read_json_document(fits, what="Session file") == {"k": "x" * 50}
    assert "over.json" in str(caught.value)
    assert "limits.persistence.max_document_bytes" in str(caught.value)
    assert "64" in str(caught.value)


def test_the_document_size_cap_is_read_from_settings_by_the_stores(
    tmp_path: Path,
) -> None:
    from fairlib.core.config import settings_overlay

    store = JsonSessionStore(tmp_path / "sessions")
    store.save("s1", [Message.user("x" * 4000)])
    checkpoint = tmp_path / "cp.json"
    AgentCheckpoint(history_length=1, metadata={"note": "x" * 4000}).save(checkpoint)
    with settings_overlay({"limits.persistence.max_document_bytes": 1024}):
        with pytest.raises(ConfigurationError, match="max_document_bytes"):
            store.load("s1")
        with pytest.raises(ConfigurationError, match="max_document_bytes"):
            AgentCheckpoint.load(checkpoint)
    assert store.load("s1") is not None
    AgentCheckpoint.load(checkpoint)


def test_the_no_follow_open_refuses_a_link_a_fifo_and_a_directory(
    tmp_path: Path,
) -> None:
    from fairlib.core.persistence import _read_json_document_no_follow

    real = tmp_path / "real.json"
    real.write_text('{"a": 1}', encoding="utf-8")
    assert _read_json_document_no_follow(real, what="Day ledger") == {"a": 1}
    link = tmp_path / "link.json"
    link.symlink_to(real)
    with pytest.raises(ConfigurationError, match="symbolic link"):
        _read_json_document_no_follow(link, what="Day ledger")
    fifo = tmp_path / "fifo.json"
    os.mkfifo(fifo)
    with pytest.raises(ConfigurationError, match="not a regular file"):
        _read_json_document_no_follow(fifo, what="Day ledger")
    folder = tmp_path / "folder.json"
    folder.mkdir()
    with pytest.raises(ConfigurationError, match="not a regular file"):
        _read_json_document_no_follow(folder, what="Day ledger")
    with pytest.raises(FileNotFoundError):
        _read_json_document_no_follow(tmp_path / "absent.json", what="Day ledger")


def test_the_confirming_directory_fsync_reports_what_it_could_not_make_durable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fairlib.core.persistence import _fsync_directory_confirmed

    monkeypatch.setattr(persistence_module, "_UNSYNCED_DIRECTORIES", set())
    assert _fsync_directory_confirmed(tmp_path) is True
    assert _fsync_directory_confirmed(tmp_path / "absent") is False
    real_fsync = os.fsync
    with monkeypatch.context() as patch:

        def cannot(fd: int) -> None:
            raise OSError(errno.EINVAL, "Invalid argument")

        patch.setattr(persistence_module.os, "fsync", cannot)
        assert _fsync_directory_confirmed(tmp_path) is True

        def failing(fd: int) -> None:
            raise OSError(errno.EIO, "Input/output error")

        patch.setattr(persistence_module.os, "fsync", failing)
        assert _fsync_directory_confirmed(tmp_path) is False
    assert os.fsync is real_fsync


class TestReadOnlyContainers:
    def test_mappings_read_read_only_and_lists_as_tuples_at_every_depth(self) -> None:
        held = read_only_containers({"a": [1, {"b": 2}]}, what="A value")
        assert held["a"][1]["b"] == 2
        assert isinstance(held["a"], tuple)
        with pytest.raises(TypeError):
            held["a"][1]["b"] = 3

    @pytest.mark.parametrize("what", ["RunState.generation_options", "A tool call"])
    def test_a_container_that_contains_itself_is_refused_naming_what(
        self, what: str
    ) -> None:
        held: dict[str, Any] = {}
        held["self"] = held
        with pytest.raises(ConfigurationError) as refused:
            read_only_containers(held, what=what)
        assert str(refused.value) == f"{what} holds a container that contains itself."

    def test_nesting_too_deep_to_copy_is_refused_naming_what(self) -> None:
        deep: Any = "leaf"
        for _ in range(100_000):
            deep = [deep]
        with pytest.raises(ConfigurationError) as refused:
            read_only_containers(deep, what="PendingCall.state")
        assert str(refused.value) == "PendingCall.state nests too deep to copy."

    @pytest.mark.parametrize("frames", range(8))
    def test_a_self_holding_list_is_refused_at_any_stack_depth(
        self, frames: int
    ) -> None:
        # Where the stack runs out decides which call raises, so the refusal is
        # tried from several depths.
        held: list[Any] = []
        held.append(held)

        def at_depth(left: int) -> Any:
            if left:
                return at_depth(left - 1)
            return plain_containers(held, what="RunState.retries")

        with pytest.raises(ConfigurationError) as refused:
            at_depth(frames)
        assert str(refused.value) == "RunState.retries holds itself or nests too deep."

    @pytest.mark.parametrize("frames", range(8))
    def test_nesting_too_deep_is_refused_at_any_stack_depth(self, frames: int) -> None:
        deep: Any = "leaf"
        for _ in range(100_000):
            deep = [deep]

        def at_depth(left: int) -> Any:
            if left:
                return at_depth(left - 1)
            return read_only_containers(deep, what="PendingCall.state")

        with pytest.raises(ConfigurationError) as refused:
            at_depth(frames)
        assert str(refused.value) == "PendingCall.state nests too deep to copy."

    def test_a_copy_written_back_is_plain_containers(self) -> None:
        held = read_only_containers({"a": [1, {"b": 2}]}, what="A value")
        assert plain_containers(held, what="A value") == {"a": [1, {"b": 2}]}

    def test_plain_containers_refuses_what_holds_itself_naming_what(self) -> None:
        held: list[Any] = []
        held.append(held)
        with pytest.raises(ConfigurationError) as refused:
            plain_containers(held, what="RunState.retries")
        assert str(refused.value) == "RunState.retries holds itself or nests too deep."
