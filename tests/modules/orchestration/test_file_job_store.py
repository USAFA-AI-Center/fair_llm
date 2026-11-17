# tests/modules/orchestration/test_file_job_store.py
"""FileJobStore: its suite, its one folder, the id alphabet and the files it cannot read."""

from __future__ import annotations

import asyncio
import fcntl
import itertools
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

import pytest

import fairlib.modules.orchestration.file_job_store as store_module
from fairlib.conformance import check_conformance
from fairlib.conformance.job_stores import JobStoreCase
from fairlib.core.errors import (
    ConfigurationError,
    DuplicateJobError,
    JobConflict,
    WorkQueueBusyError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import JobQuarantinedEvent
from fairlib.core.session_records import InputRequest, InputResponse
from fairlib.core.types import JobRecord, JobStatus
from fairlib.modules.orchestration import FileJobStore


def _store(tmp_path: Path) -> tuple[FileJobStore, list[JobQuarantinedEvent]]:
    bus = AgentEventBus()
    quarantined: list[JobQuarantinedEvent] = []
    bus.subscribe(JobQuarantinedEvent, quarantined.append)
    return FileJobStore(tmp_path / "q", events=bus), quarantined


def _job(job_id: str, **fields: Any) -> dict:
    document = {
        "job_id": job_id,
        "payload": {"goal": "x"},
        "status": "pending",
        "attempt": 0,
        "lineage": [],
    }
    document.update(fields)
    return document


def _place(tmp_path: Path, stem: str, document: Any) -> Path:
    path = tmp_path / "q" / "jobs" / f"{stem}.json"
    if isinstance(document, bytes):
        path.write_bytes(document)
    else:
        path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _reason_notes(tmp_path: Path) -> list[str]:
    return [
        p.read_text(encoding="utf-8")
        for p in (tmp_path / "q" / "corrupt").glob("*.reason")
    ]


def _refuse_moves_into_corrupt(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Make every move into corrupt/ fail; return the paths each try named."""
    real_replace = Path.replace
    tried: list[str] = []

    def refusing_replace(self: Path, target: Any) -> Path:
        if Path(target).parent.name == "corrupt":
            tried.append(str(self))
            raise PermissionError(13, "Permission denied", str(target))
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", refusing_replace)
    return tried


async def _ids(store: FileJobStore) -> list[str]:
    return [job.job_id for job in await store.list_jobs()]


# The suite and the contract


def test_the_store_passes_the_job_store_suite(tmp_path: Path) -> None:
    serial = itertools.count()

    def make() -> FileJobStore:
        return FileJobStore(tmp_path / f"store{next(serial)}")

    report = asyncio.run(
        asyncio.wait_for(
            check_conformance(JobStoreCase(make=make, timeout_seconds=60.0)), 240.0
        )
    )
    assert report.ok, report.render()
    assert not report.not_observed, report.render()


def test_the_store_refuses_a_root_or_a_bus_of_the_wrong_kind(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="root"):
        FileJobStore(7)  # pyright: ignore[reportArgumentType]
    with pytest.raises(
        ConfigurationError,
        match=r"^FileJobStore\.events takes an AgentEventBus; got object\. None is",
    ):
        FileJobStore(tmp_path / "q", events=object())  # pyright: ignore[reportArgumentType]


@pytest.mark.asyncio
async def test_every_record_is_one_file_in_one_folder(tmp_path: Path) -> None:
    store, _ = _store(tmp_path)
    record = JobRecord(job_id="j1", payload={"goal": "x"})
    await store.add(record)
    await store.swap(
        JobRecord(job_id="j1", payload={"goal": "x"}, revision=1), revision=0
    )

    root = tmp_path / "q"
    held = sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))
    assert held == [".jobs.lock", "corrupt", "jobs", "jobs/j1.json"]


@pytest.mark.asyncio
async def test_a_queue_folder_of_an_older_layout_is_not_read(tmp_path: Path) -> None:
    old = tmp_path / "q" / "pending"
    old.mkdir(parents=True)
    (old / "j1.json").write_text(json.dumps(_job("j1")), encoding="utf-8")
    store, quarantined = _store(tmp_path)

    assert await store.list_jobs() == []
    assert await store.get("j1") is None
    assert quarantined == []
    assert (old / "j1.json").exists()


@pytest.mark.asyncio
async def test_every_field_survives_a_new_store_over_the_folder(tmp_path: Path) -> None:
    ask = InputRequest(prompt="Deploy the build?", tool_name="deploy")
    record = JobRecord(
        job_id="j1",
        payload={"goal": "x", "n": [1, 2.5, None, True]},
        status=JobStatus.CLAIMED,
        attempt=3,
        worker_id="w1",
        last_error="boom",
        lineage=("w0", "w1"),
        lease_token="token",
        restart_reason="lease expired",
        restart_backoff_seconds=2.5,
        result=None,
        requests=(ask,),
        responses=(InputResponse(ask.request_id, allowed=True),),
        resumed=True,
        revision=7,
        lease_expires_at=1_000_300.25,
    )
    store, _ = _store(tmp_path)
    await store.add(record)

    assert await FileJobStore(tmp_path / "q").get("j1") == record


@pytest.mark.asyncio
async def test_a_swap_waits_for_the_lock_and_writes_nothing_when_it_is_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store_module, "_LOCK_TIMEOUT_S", 0.2)
    store, _ = _store(tmp_path)
    await store.add(JobRecord(job_id="j1", payload={}))
    before = (tmp_path / "q" / "jobs" / "j1.json").read_bytes()
    with open(tmp_path / "q" / ".jobs.lock", "a+") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX)
        with pytest.raises(WorkQueueBusyError, match="could not lock the job store"):
            await store.swap(JobRecord(job_id="j1", payload={}, revision=1), revision=0)
    assert (tmp_path / "q" / "jobs" / "j1.json").read_bytes() == before


@pytest.mark.asyncio
async def test_an_add_over_a_corrupt_file_sets_it_aside_and_writes(
    tmp_path: Path,
) -> None:
    store, quarantined = _store(tmp_path)
    _place(tmp_path, "j1", b"{not json")

    await store.add(JobRecord(job_id="j1", payload={"goal": "x"}))

    assert [event.job_id for event in quarantined] == ["j1"]
    assert await _ids(store) == ["j1"]
    with pytest.raises(DuplicateJobError):
        await store.add(JobRecord(job_id="j1", payload={}))


@pytest.mark.asyncio
async def test_a_swap_over_a_corrupt_file_is_a_conflict(tmp_path: Path) -> None:
    store, quarantined = _store(tmp_path)
    _place(tmp_path, "j1", _job("j1", lineage=5))

    with pytest.raises(JobConflict):
        await store.swap(JobRecord(job_id="j1", payload={}, revision=1), revision=0)

    assert [event.job_id for event in quarantined] == ["j1"]
    assert await store.get("j1") is None


# The quarantine event, on the loop


@pytest.mark.asyncio
async def test_the_quarantine_event_is_emitted_on_the_loop_thread(
    tmp_path: Path,
) -> None:
    bus = AgentEventBus()
    threads: list[int] = []
    bus.subscribe(
        JobQuarantinedEvent, lambda _event: threads.append(threading.get_ident())
    )
    store = FileJobStore(tmp_path / "q", events=bus)
    _place(tmp_path, "bad", _job("bad", lineage=5))

    await store.list_jobs()

    assert threads == [threading.get_ident()]


@pytest.mark.asyncio
async def test_a_cancelled_call_emits_its_quarantine_once_its_work_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, quarantined = _store(tmp_path)
    _place(tmp_path, "bad", _job("bad", lineage=5))
    entered = threading.Event()
    release = threading.Event()
    real_read = store_module.read_json_document

    def held_read(path: Any, *, what: str) -> Any:
        entered.set()
        release.wait(5.0)
        return real_read(path, what=what)

    monkeypatch.setattr(store_module, "read_json_document", held_read)
    call = asyncio.ensure_future(store.list_jobs())
    assert await asyncio.wait_for(asyncio.to_thread(entered.wait, 5.0), 10.0)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert quarantined == []

    release.set()

    async def arrived() -> None:
        while not quarantined:
            await asyncio.sleep(0.01)

    await asyncio.wait_for(arrived(), 5.0)
    assert [event.job_id for event in quarantined] == ["bad"]
    assert list((tmp_path / "q" / "jobs").glob("*.json")) == []


# The id alphabet and the files the store cannot hold


@pytest.mark.asyncio
async def test_job_ids_share_the_session_id_alphabet(tmp_path: Path) -> None:
    store, _ = _store(tmp_path)
    await store.add(JobRecord(job_id="job.v1", payload={}))
    assert await _ids(store) == ["job.v1"]
    for refused in ("x" * 129, ".x", "a/b"):
        with pytest.raises(ConfigurationError):
            await store.add(JobRecord(job_id=refused, payload={}))
        with pytest.raises(ConfigurationError):
            await store.get(refused)
        with pytest.raises(ConfigurationError):
            await store.swap(JobRecord(job_id=refused, payload={}), revision=0)


@pytest.mark.asyncio
async def test_a_129_character_job_file_is_quarantined_and_the_rest_listed(
    tmp_path: Path,
) -> None:
    store, quarantined = _store(tmp_path)
    long_id = "j" * 129
    _place(tmp_path, long_id, _job(long_id))
    await store.add(JobRecord(job_id="next-job", payload={"goal": "x"}))

    pending = await store.list_jobs(status=JobStatus.PENDING)

    assert [job.job_id for job in pending] == ["next-job"]
    assert [event.job_id for event in quarantined] == [long_id]
    targets = [p.name for p in (tmp_path / "q" / "corrupt").glob("*.json")]
    assert len(targets) == 1 and long_id not in targets[0]
    assert any(f"{long_id}.json" in note for note in _reason_notes(tmp_path))


@pytest.mark.asyncio
async def test_quarantining_a_250_character_stem_keeps_the_file(tmp_path: Path) -> None:
    store, quarantined = _store(tmp_path)
    long_id = "k" * 250
    _place(tmp_path, long_id, _job(long_id))

    assert await store.list_jobs() == []

    assert len(quarantined) == 1
    assert len(list((tmp_path / "q" / "corrupt").glob("*.json"))) == 1


@pytest.mark.asyncio
async def test_a_finished_job_file_outside_the_alphabet_is_quarantined_too(
    tmp_path: Path,
) -> None:
    store, quarantined = _store(tmp_path)
    long_id = "d" * 150
    _place(tmp_path, long_id, _job(long_id, status="succeeded", attempt=1))
    await store.add(JobRecord(job_id="other", payload={}))

    assert await _ids(store) == ["other"]

    assert [event.job_id for event in quarantined] == [long_id]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "document",
    [
        b'{"job_id": "bad\xff"}',
        _job("bad", lineage=5),
        _job("other"),
        _job("bad", revision=-1),
        _job("bad", revision=1.5),
        _job("bad", lease_expires_at="soon"),
    ],
    ids=[
        "not-utf8",
        "lineage-not-a-list",
        "job-id-not-its-name",
        "negative-revision",
        "revision-not-an-int",
        "lease-end-not-a-number",
    ],
)
async def test_a_job_file_the_record_cannot_be_built_from_is_quarantined(
    tmp_path: Path, document: Any
) -> None:
    store, quarantined = _store(tmp_path)
    _place(tmp_path, "bad", document)
    await store.add(JobRecord(job_id="next-job", payload={"goal": "x"}))

    assert await _ids(store) == ["next-job"]

    assert [event.job_id for event in quarantined] == ["bad"]
    assert await store.get("bad") is None


@pytest.mark.asyncio
async def test_an_overflowing_number_field_is_quarantined(tmp_path: Path) -> None:
    store, quarantined = _store(tmp_path)
    # 1e400 decodes to an infinite float, which no int or finite number is.
    fields = ("attempt", "restart_backoff_seconds", "revision", "lease_expires_at")
    for index, field in enumerate(fields):
        stem = f"{index}-{field.replace('_', '-')}"
        document = {k: v for k, v in _job(stem).items() if k != field}
        text = json.dumps(document)[:-1] + f', "{field}": 1e400}}'
        (tmp_path / "q" / "jobs" / f"{stem}.json").write_text(text, encoding="utf-8")
    await store.add(JobRecord(job_id="next-job", payload={"goal": "x"}))

    assert await _ids(store) == ["next-job"]

    assert len(quarantined) == len(fields)


@pytest.mark.asyncio
async def test_a_back_off_too_large_for_a_float_is_quarantined(tmp_path: Path) -> None:
    store, quarantined = _store(tmp_path)
    text = (
        json.dumps(_job("huge"))[:-1]
        + ', "restart_backoff_seconds": 1'
        + "0" * 400
        + "}"
    )
    (tmp_path / "q" / "jobs" / "huge.json").write_text(text, encoding="utf-8")
    await store.add(JobRecord(job_id="next-job", payload={"goal": "x"}))

    assert await _ids(store) == ["next-job"]
    assert [event.job_id for event in quarantined] == ["huge"]
    assert await store.get("huge") is None


@pytest.mark.asyncio
async def test_a_quarantine_whose_move_fails_leaves_the_job_file_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    store, quarantined = _store(tmp_path)
    bad = _place(tmp_path, "bad", _job("bad", lineage=5))
    _refuse_moves_into_corrupt(monkeypatch)
    caplog.set_level(logging.WARNING)

    assert await store.list_jobs() == []

    assert bad.exists()
    assert quarantined == []
    assert list((tmp_path / "q" / "corrupt").iterdir()) == []
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("bad.json" in text and "left in place" in text for text in warnings)


@pytest.mark.asyncio
async def test_a_file_name_holding_a_newline_never_starts_a_second_log_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    store, quarantined = _store(tmp_path)
    _place(tmp_path, "bad name\nINJECT", _job("x"))
    unmovable = _place(tmp_path, "stuck name\nINJECT", _job("y"))
    real_replace = Path.replace

    def refusing_replace(self: Path, target: Any) -> Path:
        if self == unmovable:
            raise PermissionError(13, "Permission denied", str(target))
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", refusing_replace)
    caplog.set_level(logging.WARNING)

    await store.list_jobs()

    assert len(quarantined) == 1 and "\n" not in quarantined[0].job_id
    assert all("\n" not in note for note in _reason_notes(tmp_path))
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings and all("\n" not in text for text in warnings)


@pytest.mark.asyncio
async def test_job_files_and_folders_are_private_under_any_umask(
    tmp_path: Path,
) -> None:
    previous = os.umask(0o022)
    try:
        store, _ = _store(tmp_path)
        await store.add(JobRecord(job_id="j1", payload={}))
        added = (tmp_path / "q" / "jobs" / "j1.json").stat().st_mode
        await store.swap(JobRecord(job_id="j1", payload={}, revision=1), revision=0)
        swapped = (tmp_path / "q" / "jobs" / "j1.json").stat().st_mode
    finally:
        os.umask(previous)

    assert [m & 0o777 for m in (added, swapped)] == [0o600, 0o600]
    folders = [tmp_path / "q", tmp_path / "q" / "jobs", tmp_path / "q" / "corrupt"]
    assert [p.stat().st_mode & 0o777 for p in folders] == [0o700] * 3


def test_the_store_fails_when_private_permissions_cannot_be_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_chmod(*_args: Any, **_kwargs: Any) -> None:
        raise PermissionError("chmod denied")

    monkeypatch.setattr(store_module.os, "chmod", fail_chmod)
    with pytest.raises(PermissionError, match="chmod denied"):
        FileJobStore(tmp_path / "q")


# Files whose move into corrupt/ keeps failing


@pytest.mark.asyncio
async def test_a_quarantine_that_keeps_failing_warns_once_per_file_per_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    store, _quarantined = _store(tmp_path)
    _place(tmp_path, "bad", _job("bad", lineage=5))
    _refuse_moves_into_corrupt(monkeypatch)
    caplog.set_level(logging.WARNING)

    def _left_in_place() -> int:
        return sum(
            1
            for r in caplog.records
            if r.levelno == logging.WARNING and "left in place" in r.getMessage()
        )

    for _ in range(3):
        assert await store.list_jobs(status=JobStatus.PENDING) == []
        await store.list_jobs()
    assert _left_in_place() == 1

    second, _ = _store(tmp_path)
    assert await second.list_jobs() == []
    assert _left_in_place() == 2


@pytest.mark.asyncio
async def test_the_unmovable_files_a_store_remembers_are_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store_module, "_UNMOVABLE_WARNED_MAX", 2)
    store, _quarantined = _store(tmp_path)
    placed = [
        _place(tmp_path, name, _job(name, lineage=5))
        for name in ("bad1", "bad2", "bad3")
    ]
    _refuse_moves_into_corrupt(monkeypatch)
    for _ in range(3):
        assert await store.list_jobs() == []
        assert len(store._unmovable_warned) <= 2

    # Files that are gone are forgotten before a new one is remembered.
    for path in placed:
        path.unlink()
    _place(tmp_path, "bad4", _job("bad4", lineage=5))
    assert await store.list_jobs() == []
    assert [Path(p).name for p in store._unmovable_warned] == ["bad4.json"]


@pytest.mark.asyncio
async def test_unmovable_files_past_the_bound_are_counted_in_one_warning_and_never_renamed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Past the bound, the count is warned once while it holds; no file is named twice."""
    store, _quarantined = _store(tmp_path)
    total = store_module._UNMOVABLE_WARNED_MAX + 76
    for index in range(total):
        _place(tmp_path, f"bad{index:05d}", _job(f"bad{index:05d}", lineage=5))
    replaced = _refuse_moves_into_corrupt(monkeypatch)

    lexists_calls: list[str] = []
    real_lexists = os.path.lexists

    def counting_lexists(path: Any) -> bool:
        lexists_calls.append(str(path))
        return real_lexists(path)

    monkeypatch.setattr(store_module.os.path, "lexists", counting_lexists)
    caplog.set_level(logging.WARNING)
    named: list[str] = []
    summaries: list[list[str]] = []
    attempts: list[int] = []
    remembered: list[int] = []
    for _ in range(3):
        caplog.clear()
        replaced.clear()
        await store.list_jobs()
        attempts.append(len(replaced))
        remembered.append(len(store._unmovable_warned))
        messages = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        named.extend(m for m in messages if "is left in place" in m)
        summaries.append([m for m in messages if "more job file" in m])

    assert len(named) == store_module._UNMOVABLE_WARNED_MAX
    assert len(set(named)) == len(named)
    assert [len(s) for s in summaries] == [1, 0, 0]
    assert " 76 more job file" in summaries[0][0]
    assert (
        f"; {store_module._UNMOVABLE_WARNED_MAX} such files are named already"
        in summaries[0][0]
    )
    # The bookkeeping costs nothing per file past the bound: every scan
    # tries each file's move once, checks no path for existence, and
    # remembers no more than the bound.
    assert attempts == [total, total, total]
    assert lexists_calls == []
    assert remembered == [store_module._UNMOVABLE_WARNED_MAX] * 3


@pytest.mark.asyncio
async def test_a_remembered_unmovable_file_that_leaves_the_folder_is_forgotten_at_the_next_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    store, _quarantined = _store(tmp_path)
    kept = _place(tmp_path, "kept", _job("kept", lineage=5))
    removed = _place(tmp_path, "removed", _job("removed", lineage=5))
    _refuse_moves_into_corrupt(monkeypatch)
    caplog.set_level(logging.WARNING)
    await store.list_jobs()
    assert sorted(Path(p).name for p in store._unmovable_warned) == [
        "kept.json",
        "removed.json",
    ]

    removed.unlink()
    caplog.clear()
    await store.list_jobs()
    assert [Path(p).name for p in store._unmovable_warned] == ["kept.json"]
    assert not [r for r in caplog.records if "is left in place" in r.getMessage()]

    # Back in the folder, it is a new file to the store and is named again.
    _place(tmp_path, "removed", _job("removed", lineage=5))
    caplog.clear()
    await store.list_jobs()
    renamed = [
        r.getMessage() for r in caplog.records if "is left in place" in r.getMessage()
    ]
    assert len(renamed) == 1 and "removed.json" in renamed[0]
    assert kept.exists()


@pytest.mark.asyncio
async def test_a_steady_flood_of_unmovable_files_past_the_bound_is_counted_in_one_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The count past the bound is warned again only when it changes."""
    monkeypatch.setattr(store_module, "_UNMOVABLE_WARNED_MAX", 4)
    store, _quarantined = _store(tmp_path)
    for index in range(7):
        _place(tmp_path, f"bad{index}", _job(f"bad{index}", lineage=5))
    _refuse_moves_into_corrupt(monkeypatch)
    caplog.set_level(logging.WARNING)

    def summaries() -> list[str]:
        return [
            r.getMessage() for r in caplog.records if "more job file" in r.getMessage()
        ]

    for _ in range(5):
        await store.list_jobs()
        assert await store.list_jobs(status=JobStatus.PENDING) == []
    assert len(summaries()) == 1
    assert " 3 more job file" in summaries()[0]
    assert "; 4 such files are named already" in summaries()[0]

    # One more unmovable file changes the count: one more warning, then quiet.
    _place(tmp_path, "bad7", _job("bad7", lineage=5))
    caplog.clear()
    for _ in range(5):
        await store.list_jobs()
        assert await store.list_jobs(status=JobStatus.PENDING) == []
    assert len(summaries()) == 1
    assert " 4 more job file" in summaries()[0]
    assert "; 4 such files are named already" in summaries()[0]
