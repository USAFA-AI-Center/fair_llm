# tests/core/test_file_session_store.py
"""FileSessionStore: one JSON document per session, rewritten whole under a flock."""

from __future__ import annotations

import asyncio
import functools
import io
import json
import multiprocessing
import time
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

import fairlib
import fairlib.core.file_session_store as store_module
from fairlib.conformance import CheckStatus, check_conformance
from fairlib.conformance.session_stores import SessionStoreCase
from fairlib.core.errors import ConfigurationError
from fairlib.core.file_session_store import FileSessionStore
from fairlib.core.interfaces.session_store import AbstractSessionStore
from fairlib.core.message import Message
from fairlib.core.session_records import Commit
from tests.core.session_store_children import (
    BATCH,
    appeared,
    commits,
    race_for_position,
)
from tests.core.torn_writes import torn_writes

pytest.importorskip("fcntl")

_CRASH = "an_append_survives_the_death_of_its_process"
# The longest a child may take to reach its mark, or to end once killed.
_CHILD_BOUND_S = 30.0
_REAL_OPEN = io.open


def _names(directory: Path) -> set:
    return {path.name for path in directory.iterdir()}


def _session_files(directory: Path) -> list:
    return sorted(p.name for p in directory.iterdir() if not p.name.startswith("."))


def _run(coroutine: Any) -> Any:
    return asyncio.run(asyncio.wait_for(coroutine, _CHILD_BOUND_S))


def _reaped(child: Any) -> None:
    child.kill()
    child.join(timeout=_CHILD_BOUND_S)
    assert child.exitcode is not None, "the child did not end once killed"
    child.close()


# The construction and the contract.


def test_it_is_the_contract_and_its_constructor_touches_no_file(
    tmp_path: Path,
) -> None:
    store = FileSessionStore(tmp_path / "sessions")
    assert isinstance(store, AbstractSessionStore)
    assert fairlib.FileSessionStore is FileSessionStore
    assert not (tmp_path / "sessions").exists()
    assert _run(store.read("never")) == ()
    assert _run(store.list_sessions()) == ()
    assert _run(store.exists("never")) is False
    assert not (tmp_path / "sessions").exists()


@pytest.mark.parametrize("bad", [None, 7, b"dir", ["dir"]])
def test_a_directory_that_is_no_path_is_refused(bad: Any) -> None:
    with pytest.raises(ConfigurationError):
        FileSessionStore(bad)


@pytest.mark.parametrize(
    "session_id", [".hidden", "a/b", "", "x" * 129, "sp ace", 7, "..", None]
)
def test_a_session_id_outside_the_alphabet_is_refused_by_every_member(
    tmp_path: Path, session_id: Any
) -> None:
    store = FileSessionStore(tmp_path)
    for begin in (
        lambda: store.append(session_id, commits("s1", 0, 0), expected_position=0),
        lambda: store.read(session_id),
        lambda: store.fork(session_id, "s2", 0),
        lambda: store.fork("s1", session_id, 0),
        lambda: store.exists(session_id),
        lambda: store.delete(session_id),
        lambda: store.drop(session_id, [0]),
    ):
        with pytest.raises(ConfigurationError):
            _run(begin())
    assert _names(tmp_path) == set()


def test_the_store_passes_the_suite_and_the_crash_row_is_observed(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "sessions"
    make = functools.partial(FileSessionStore, str(directory))
    report = asyncio.run(
        asyncio.wait_for(
            check_conformance(SessionStoreCase(make=make, timeout_seconds=60.0)), 240.0
        )
    )
    assert report.ok, report.render()
    assert not report.not_observed, report.render()
    crash = next(f for f in report.findings if f.check == _CRASH)
    assert crash.status is CheckStatus.PASSED
    assert "trials" in crash.detail
    assert sorted(directory.glob("*.json")) == []


# Durability: a torn write, a killed writer, a lock another process holds.


@pytest.mark.asyncio
async def test_a_torn_write_leaves_the_session_whole_and_no_temp_file(
    tmp_path: Path,
) -> None:
    store = FileSessionStore(tmp_path)
    first = commits("s1", 0, 0)
    await store.append("s1", first, expected_position=0)
    with torn_writes():
        with pytest.raises(OSError):
            await store.append("s1", commits("s1", BATCH, 1), expected_position=BATCH)
    back = await store.read("s1")
    assert [r.to_dict() for r in back] == [r.to_dict() for r in first]
    assert _session_files(tmp_path) == ["s1.json"]
    assert not any(name.endswith(".tmp") for name in _names(tmp_path))
    await store.append("s1", commits("s1", BATCH, 1), expected_position=BATCH)
    assert len(await store.read("s1")) == 2 * BATCH


def _half_then_wait(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
    """io.open for the stalled writer: a write handle writes half, marks, then waits to be killed."""
    handle = _REAL_OPEN(file, mode, *args, **kwargs)
    if not any(flag in mode for flag in "wax+"):
        return handle

    class _Stalled:
        def write(self, data: Any) -> int:
            written = handle.write(data[: max(1, len(data) // 2)])
            handle.flush()
            Path(_half_then_wait.ready).touch()  # pyright: ignore[reportFunctionMemberAccess]
            time.sleep(_CHILD_BOUND_S * 2)
            return written

        def __getattr__(self, name: str) -> Any:
            return getattr(handle, name)

        def __enter__(self) -> "_Stalled":
            return self

        def __exit__(self, *exc_info: object) -> bool:
            handle.close()
            return False

    return _Stalled()


def stall_mid_write(directory: str, session_id: str, ready: str) -> None:
    """The child the killed-writer test starts: it dies holding the lock, mid-write."""
    _half_then_wait.ready = ready  # pyright: ignore[reportFunctionMemberAccess]
    store = FileSessionStore(directory)
    with mock.patch.object(io, "open", _half_then_wait):
        asyncio.run(
            store.append(
                session_id, commits(session_id, BATCH, 1), expected_position=BATCH
            )
        )


@pytest.mark.asyncio
async def test_a_writer_killed_mid_write_leaves_the_session_whole_and_a_peer_waits_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FileSessionStore(tmp_path)
    first = commits("s1", 0, 0)
    await store.append("s1", first, expected_position=0)
    ready = tmp_path / "ready-mark"
    child = multiprocessing.get_context("spawn").Process(
        target=stall_mid_write, args=(str(tmp_path), "s1", str(ready)), daemon=True
    )
    child.start()
    try:
        assert appeared(ready, _CHILD_BOUND_S), "the child never reached its write"
        monkeypatch.setattr(store_module, "_LOCK_TIMEOUT_S", 0.2)
        with pytest.raises(ConfigurationError, match="lock"):
            await store.append("s1", commits("s1", BATCH, 2), expected_position=BATCH)
    finally:
        _reaped(child)
    assert [r.to_dict() for r in await store.read("s1")] == [r.to_dict() for r in first]
    assert any(name.endswith(".tmp") for name in _names(tmp_path)), (
        "the killed writer left its half-written file, as a real kill does"
    )
    assert await store.list_sessions() == ("s1",)
    await store.append("s1", commits("s1", BATCH, 2), expected_position=BATCH)
    batches = []
    for record in await store.read("s1"):
        assert isinstance(record, Commit) and isinstance(record.content, Message)
        batches.append(dict(record.content.metadata)["batch"])
    assert batches == [0] * BATCH + [2] * BATCH


def test_two_processes_racing_one_position_leave_one_whole_batch(
    tmp_path: Path,
) -> None:
    make = functools.partial(FileSessionStore, str(tmp_path))
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    outcomes = [tmp_path / f"outcome-{i}" for i in range(2)]
    racers = [
        ctx.Process(
            target=race_for_position,
            args=(make, "s1", i, barrier, str(outcomes[i])),
            daemon=True,
        )
        for i in range(2)
    ]
    for racer in racers:
        racer.start()
    try:
        for racer in racers:
            racer.join(timeout=_CHILD_BOUND_S)
            assert racer.exitcode == 0, "a racer did not end cleanly"
    finally:
        for racer in racers:
            _reaped(racer)
    results = [path.read_text(encoding="utf-8") for path in outcomes]
    assert sorted(results) == ["PositionConflict", "won"], results
    winner = results.index("won")
    back = _run(make().read("s1"))
    assert [dict(r.content.metadata)["batch"] for r in back] == [winner] * BATCH
    assert [r.position for r in back] == list(range(BATCH))


# The document on disk.


@pytest.mark.asyncio
async def test_a_planted_document_with_a_newer_format_version_is_refused_on_read(
    tmp_path: Path,
) -> None:
    store = FileSessionStore(tmp_path)
    documents = [r.to_dict() for r in commits("s1", 0, 0)]
    documents[-1]["format_version"] = 2
    (tmp_path / "s1.json").write_text(json.dumps(documents), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="newer"):
        await store.read("s1")
    with pytest.raises(ConfigurationError, match="newer"):
        await store.append("s1", commits("s1", BATCH, 1), expected_position=BATCH)
    assert json.loads((tmp_path / "s1.json").read_text(encoding="utf-8")) == documents


@pytest.mark.asyncio
@pytest.mark.parametrize("planted", ['{"records": []}', "[1, 2]", "[]", "not json"])
async def test_a_planted_document_of_another_shape_is_refused_typed(
    tmp_path: Path, planted: str
) -> None:
    store = FileSessionStore(tmp_path)
    (tmp_path / "s1.json").write_text(planted, encoding="utf-8")
    with pytest.raises(ConfigurationError):
        await store.read("s1")
    with pytest.raises(ConfigurationError):
        await store.append("s1", commits("s1", 0, 0), expected_position=0)
    assert (tmp_path / "s1.json").read_text(encoding="utf-8") == planted


@pytest.mark.asyncio
async def test_the_directory_holds_only_session_files_and_the_lock(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "sessions"
    store = FileSessionStore(directory)
    await store.append("s1", commits("s1", 0, 0), expected_position=0)
    await store.append("s1", commits("s1", BATCH, 1), expected_position=BATCH)
    await store.fork("s1", "s2", BATCH)
    await store.drop("s1", [0, 1])
    await store.delete("s2")
    assert _session_files(directory) == ["s1.json"]
    hidden = _names(directory) - {"s1.json"}
    assert len(hidden) == 1 and not any(name.endswith(".tmp") for name in hidden)
    assert await store.list_sessions() == ("s1",)
    document = json.loads((directory / "s1.json").read_text(encoding="utf-8"))
    assert [doc["position"] for doc in document] == [2, 3, 4, 5, 6, 7]
    assert list(document[0]) == list(commits("s1", 0, 0)[0].to_dict())
