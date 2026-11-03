# <NOT_REVIEWED>
"""The work queue's id alphabet and the job files it cannot read."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import pytest

import fairlib.modules.orchestration.queue as queue_module
from fairlib.core.errors import ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import JobQuarantinedEvent
from fairlib.modules.orchestration import FileWorkQueue


def _queue(tmp_path: Path) -> tuple[FileWorkQueue, list[JobQuarantinedEvent]]:
    bus = AgentEventBus()
    quarantined: list[JobQuarantinedEvent] = []
    bus.subscribe(JobQuarantinedEvent, quarantined.append)
    return FileWorkQueue(tmp_path / "q", events=bus), quarantined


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


def _place(tmp_path: Path, folder: str, stem: str, document: Any) -> Path:
    path = tmp_path / "q" / folder / f"{stem}.json"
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


@pytest.mark.asyncio
async def test_job_ids_share_the_session_id_alphabet(tmp_path: Path) -> None:
    queue, _ = _queue(tmp_path)
    assert (await queue.enqueue({}, job_id="job.v1")).job_id == "job.v1"
    for refused in ("x" * 129, ".x", "a/b"):
        with pytest.raises(ConfigurationError):
            await queue.enqueue({}, job_id=refused)


@pytest.mark.asyncio
async def test_a_129_character_pending_job_is_quarantined_and_the_next_claimed(
    tmp_path: Path,
) -> None:
    queue, quarantined = _queue(tmp_path)
    long_id = "j" * 129
    _place(tmp_path, "pending", long_id, _job(long_id))
    await queue.enqueue({"goal": "x"}, job_id="next-job")

    claimed = await queue.claim(worker_id="w")

    assert claimed is not None and claimed.job_id == "next-job"
    assert [event.job_id for event in quarantined] == [long_id]
    targets = [p.name for p in (tmp_path / "q" / "corrupt").glob("*.json")]
    assert len(targets) == 1 and long_id not in targets[0]
    assert any(f"{long_id}.json" in note for note in _reason_notes(tmp_path))


@pytest.mark.asyncio
async def test_quarantining_a_250_character_stem_keeps_the_file(tmp_path: Path) -> None:
    queue, quarantined = _queue(tmp_path)
    long_id = "k" * 250
    _place(tmp_path, "pending", long_id, _job(long_id))

    assert await queue.claim(worker_id="w") is None

    assert len(quarantined) == 1
    assert len(list((tmp_path / "q" / "corrupt").glob("*.json"))) == 1


@pytest.mark.asyncio
async def test_an_expired_claimed_150_character_job_is_quarantined(
    tmp_path: Path,
) -> None:
    queue, quarantined = _queue(tmp_path)
    long_id = "c" * 150
    _place(tmp_path, "claimed", long_id, _job(long_id, status="claimed", attempt=1))
    marker = tmp_path / "q" / "claimed" / f"{long_id}.claim"
    marker.write_text(json.dumps({"worker_id": "gone"}), encoding="utf-8")
    old = time.time() - 3600
    os.utime(marker, (old, old))
    await queue.enqueue({"goal": "x"}, job_id="next-job")

    claimed = await queue.claim(worker_id="w")

    assert claimed is not None and claimed.job_id == "next-job"
    assert not marker.exists()
    assert [event.job_id for event in quarantined] == [long_id]


@pytest.mark.asyncio
async def test_a_150_character_succeeded_job_in_done_is_omitted_by_list_jobs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    queue, quarantined = _queue(tmp_path)
    long_id = "d" * 150
    finished = _place(
        tmp_path, "done", long_id, _job(long_id, status="succeeded", attempt=1)
    )
    await queue.enqueue({"goal": "x"}, job_id="other")
    caplog.set_level(logging.WARNING)

    assert [job.job_id for job in await queue.list_jobs()] == ["other"]

    assert finished.exists()
    assert quarantined == []
    assert any(
        f"{long_id}.json" in r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "document",
    [b'{"job_id": "bad\xff"}', _job("bad", lineage=5)],
    ids=["not-utf8", "lineage-not-a-list"],
)
async def test_a_job_file_the_record_cannot_be_built_from_is_quarantined(
    tmp_path: Path, document: Any
) -> None:
    queue, quarantined = _queue(tmp_path)
    _place(tmp_path, "pending", "bad", document)
    await queue.enqueue({"goal": "x"}, job_id="next-job")

    claimed = await queue.claim(worker_id="w")

    assert claimed is not None and claimed.job_id == "next-job"
    assert [event.job_id for event in quarantined] == ["bad"]
    assert [job.job_id for job in await queue.list_jobs()] == ["next-job"]


@pytest.mark.asyncio
async def test_an_overflowing_attempt_or_back_off_is_quarantined(
    tmp_path: Path,
) -> None:
    queue, quarantined = _queue(tmp_path)
    # 1e400 decodes to an infinite float, which no int or finite back-off is.
    for stem, field in (
        ("a-attempt", "attempt"),
        ("b-backoff", "restart_backoff_seconds"),
    ):
        text = json.dumps(_job(stem))[:-1] + f', "{field}": 1e400}}'
        if field == "attempt":
            text = text.replace('"attempt": 0, ', "")
        path = tmp_path / "q" / "pending" / f"{stem}.json"
        path.write_text(text, encoding="utf-8")
    await queue.enqueue({"goal": "x"}, job_id="next-job")

    claimed = await queue.claim(worker_id="w")

    assert claimed is not None and claimed.job_id == "next-job"
    assert sorted(event.job_id for event in quarantined) == ["a-attempt", "b-backoff"]
    assert [job.job_id for job in await queue.list_jobs()] == ["next-job"]


@pytest.mark.asyncio
async def test_a_back_off_too_large_for_a_float_is_quarantined(tmp_path: Path) -> None:
    queue, quarantined = _queue(tmp_path)
    text = (
        json.dumps(_job("huge"))[:-1]
        + ', "restart_backoff_seconds": 1'
        + "0" * 400
        + "}"
    )
    (tmp_path / "q" / "pending" / "huge.json").write_text(text, encoding="utf-8")
    await queue.enqueue({"goal": "x"}, job_id="next-job")

    claimed = await queue.claim(worker_id="w")

    assert claimed is not None and claimed.job_id == "next-job"
    assert [event.job_id for event in quarantined] == ["huge"]
    assert [job.job_id for job in await queue.list_jobs()] == ["next-job"]
    assert await queue.get("huge") is None


@pytest.mark.asyncio
async def test_a_quarantine_whose_move_fails_leaves_the_job_file_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    queue, quarantined = _queue(tmp_path)
    bad = _place(tmp_path, "pending", "bad", _job("bad", lineage=5))
    real_replace = Path.replace

    def refusing_replace(self: Path, target: Any) -> Path:
        if Path(target).parent.name == "corrupt":
            raise PermissionError(13, "Permission denied", str(target))
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", refusing_replace)
    caplog.set_level(logging.WARNING)

    assert await queue.claim(worker_id="w") is None

    assert bad.exists()
    assert quarantined == []
    assert list((tmp_path / "q" / "corrupt").iterdir()) == []
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("bad.json" in text and "left in place" in text for text in warnings)


@pytest.mark.asyncio
async def test_a_file_name_holding_a_newline_never_starts_a_second_log_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    queue, quarantined = _queue(tmp_path)
    stem = "bad name\nINJECT"
    _place(tmp_path, "done", stem, _job("x", status="succeeded"))
    _place(tmp_path, "pending", stem, _job("x"))
    caplog.set_level(logging.WARNING)

    await queue.list_jobs()
    await queue.claim(worker_id="w")

    assert len(quarantined) == 1 and "\n" not in quarantined[0].job_id
    assert all("\n" not in note for note in _reason_notes(tmp_path))
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings and all("\n" not in text for text in warnings)


@pytest.mark.asyncio
async def test_the_skipped_file_warning_names_the_first_twenty_and_counts_the_rest(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    queue, _ = _queue(tmp_path)
    for index in range(30):
        stem = f".hidden{index:02d}"
        _place(tmp_path, "done", stem, _job(stem, status="succeeded"))
    caplog.set_level(logging.WARNING)

    await queue.list_jobs()

    (text,) = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert ".hidden19.json" in text
    assert ".hidden20.json" not in text
    assert "and 10 more" in text


@pytest.mark.asyncio
async def test_job_files_and_claim_markers_are_private_under_any_umask(
    tmp_path: Path,
) -> None:
    previous = os.umask(0o022)
    try:
        queue, _ = _queue(tmp_path)
        await queue.enqueue({"goal": "x"}, job_id="j1")
        pending_mode = (tmp_path / "q" / "pending" / "j1.json").stat().st_mode
        claimed = await queue.claim(worker_id="w")
        assert claimed is not None
        claimed_mode = (tmp_path / "q" / "claimed" / "j1.json").stat().st_mode
        marker_mode = (tmp_path / "q" / "claimed" / "j1.claim").stat().st_mode
    finally:
        os.umask(previous)

    assert [m & 0o777 for m in (pending_mode, claimed_mode, marker_mode)] == [
        0o600,
        0o600,
        0o600,
    ]


@pytest.mark.asyncio
async def test_a_quarantine_that_keeps_failing_warns_once_per_file_per_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    queue, _quarantined = _queue(tmp_path)
    _place(tmp_path, "pending", "bad", _job("bad", lineage=5))
    real_replace = Path.replace

    def refusing_replace(self: Path, target: Any) -> Path:
        if Path(target).parent.name == "corrupt":
            raise PermissionError(13, "Permission denied", str(target))
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", refusing_replace)
    caplog.set_level(logging.WARNING)

    def _left_in_place() -> int:
        return sum(
            1
            for r in caplog.records
            if r.levelno == logging.WARNING and "left in place" in r.getMessage()
        )

    for _ in range(3):
        assert await queue.claim(worker_id="w") is None
        await queue.list_jobs()
    assert _left_in_place() == 1

    second, _ = _queue(tmp_path)
    assert await second.claim(worker_id="w") is None
    assert _left_in_place() == 2


@pytest.mark.asyncio
async def test_the_unmovable_files_a_queue_remembers_are_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(queue_module, "_UNMOVABLE_WARNED_MAX", 2)
    queue, _quarantined = _queue(tmp_path)
    placed = [
        _place(tmp_path, "pending", name, _job(name, lineage=5))
        for name in ("bad1", "bad2", "bad3")
    ]
    real_replace = Path.replace

    def refusing_replace(self: Path, target: Any) -> Path:
        if Path(target).parent.name == "corrupt":
            raise PermissionError(13, "Permission denied", str(target))
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", refusing_replace)
    for _ in range(3):
        assert await queue.claim(worker_id="w") is None
        assert len(queue._unmovable_warned) <= 2

    # Files that are gone are forgotten before a new one is remembered.
    for path in placed:
        path.unlink()
    _place(tmp_path, "pending", "bad4", _job("bad4", lineage=5))
    assert await queue.claim(worker_id="w") is None
    assert [Path(p).name for p in queue._unmovable_warned] == ["bad4.json"]


@pytest.mark.asyncio
async def test_unmovable_files_past_the_bound_are_counted_in_one_warning_and_never_renamed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Past the bound, the count is warned once while it holds; no file is named twice."""
    queue, _quarantined = _queue(tmp_path)
    total = queue_module._UNMOVABLE_WARNED_MAX + 76
    for index in range(total):
        _place(tmp_path, "pending", f"bad{index:05d}", _job("x", lineage=5))
    real_replace = Path.replace

    replaced: list[str] = []

    def refusing_replace(self: Path, target: Any) -> Path:
        if Path(target).parent.name == "corrupt":
            replaced.append(str(self))
            raise PermissionError(13, "Permission denied", str(target))
        return real_replace(self, target)

    lexists_calls: list[str] = []
    real_lexists = os.path.lexists

    def counting_lexists(path: Any) -> bool:
        lexists_calls.append(str(path))
        return real_lexists(path)

    monkeypatch.setattr(Path, "replace", refusing_replace)
    monkeypatch.setattr(queue_module.os.path, "lexists", counting_lexists)
    caplog.set_level(logging.WARNING)
    named: list[str] = []
    summaries: list[list[str]] = []
    attempts: list[int] = []
    remembered: list[int] = []
    for _ in range(3):
        caplog.clear()
        replaced.clear()
        await queue.list_jobs()
        attempts.append(len(replaced))
        remembered.append(len(queue._unmovable_warned))
        messages = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        named.extend(m for m in messages if "is left in place" in m)
        summaries.append([m for m in messages if "more job file" in m])

    assert len(named) == queue_module._UNMOVABLE_WARNED_MAX
    assert len(set(named)) == len(named)
    assert [len(s) for s in summaries] == [1, 0, 0]
    assert " 76 more job file" in summaries[0][0]
    assert (
        f"; {queue_module._UNMOVABLE_WARNED_MAX} such files are named already"
        in summaries[0][0]
    )
    # The bookkeeping costs nothing per file past the bound: every scan
    # tries each file's move once, checks no path for existence, and
    # remembers no more than the bound.
    assert attempts == [total, total, total]
    assert lexists_calls == []
    assert remembered == [queue_module._UNMOVABLE_WARNED_MAX] * 3


@pytest.mark.asyncio
async def test_a_remembered_unmovable_file_that_leaves_its_folder_is_forgotten_at_the_next_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    queue, _quarantined = _queue(tmp_path)
    kept = _place(tmp_path, "pending", "kept", _job("kept", lineage=5))
    removed = _place(tmp_path, "pending", "removed", _job("removed", lineage=5))
    real_replace = Path.replace

    def refusing_replace(self: Path, target: Any) -> Path:
        if Path(target).parent.name == "corrupt":
            raise PermissionError(13, "Permission denied", str(target))
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", refusing_replace)
    caplog.set_level(logging.WARNING)
    await queue.list_jobs()
    assert sorted(Path(p).name for p in queue._unmovable_warned) == [
        "kept.json",
        "removed.json",
    ]

    removed.unlink()
    caplog.clear()
    await queue.list_jobs()
    assert [Path(p).name for p in queue._unmovable_warned] == ["kept.json"]
    assert not [r for r in caplog.records if "is left in place" in r.getMessage()]

    # Back in the folder, it is a new file to the queue and is named again.
    _place(tmp_path, "pending", "removed", _job("removed", lineage=5))
    caplog.clear()
    await queue.list_jobs()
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
    monkeypatch.setattr(queue_module, "_UNMOVABLE_WARNED_MAX", 4)
    queue, _quarantined = _queue(tmp_path)
    for index in range(7):
        _place(tmp_path, "pending", f"bad{index}", _job("x", lineage=5))
    real_replace = Path.replace

    def refusing_replace(self: Path, target: Any) -> Path:
        if Path(target).parent.name == "corrupt":
            raise PermissionError(13, "Permission denied", str(target))
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", refusing_replace)
    caplog.set_level(logging.WARNING)

    def summaries() -> list[str]:
        return [
            r.getMessage() for r in caplog.records if "more job file" in r.getMessage()
        ]

    for _ in range(5):
        await queue.list_jobs()
        assert await queue.claim(worker_id="w") is None
    assert len(summaries()) == 1
    assert " 3 more job file" in summaries()[0]
    assert "; 4 such files are named already" in summaries()[0]

    # One more unmovable file changes the count: one more warning, then quiet.
    _place(tmp_path, "pending", "bad7", _job("x", lineage=5))
    caplog.clear()
    for _ in range(5):
        await queue.list_jobs()
        assert await queue.claim(worker_id="w") is None
    assert len(summaries()) == 1
    assert " 4 more job file" in summaries()[0]
    assert "; 4 such files are named already" in summaries()[0]


async def _claimed_job(
    queue: FileWorkQueue, job_id: str, worker: str
) -> tuple[Path, str]:
    await queue.enqueue({"goal": job_id}, job_id=job_id)
    record = await queue.claim(worker_id=worker)
    assert record is not None and record.job_id == job_id
    assert record.lease_token is not None
    return queue._claimed / f"{job_id}.claim", record.lease_token


@pytest.mark.parametrize(
    "marker",
    [b'{"worker_id": "w\xff"}', b"[" * 100_000, b"9" * 5000],
    ids=["bad_utf8", "deep_nesting", "long_number"],
)
@pytest.mark.asyncio
async def test_a_malformed_claim_marker_refuses_that_jobs_calls_typed(
    tmp_path: Path, marker: bytes
) -> None:
    queue, _ = _queue(tmp_path)
    path, token = await _claimed_job(queue, "j1", "w")
    path.write_bytes(marker)
    for call in (
        lambda: queue.renew("j1", worker_id="w", lease_token=token),
        lambda: queue.release("j1", worker_id="w", lease_token=token),
        lambda: queue.complete("j1", succeeded=True, worker_id="w", lease_token=token),
    ):
        with pytest.raises(ConfigurationError, match="corrupt claim marker"):
            await call()


@pytest.mark.asyncio
async def test_a_malformed_claim_marker_leaves_every_other_job_working(
    tmp_path: Path,
) -> None:
    queue, _ = _queue(tmp_path)
    bad, _ = await _claimed_job(queue, "j1", "w1")
    _, token = await _claimed_job(queue, "j2", "w2")
    bad.write_bytes(b"not json at all")
    await queue.renew("j2", worker_id="w2", lease_token=token)
    finished = await queue.complete(
        "j2", succeeded=True, worker_id="w2", lease_token=token
    )
    assert finished.status.value == "succeeded"
    assert {record.job_id for record in await queue.list_jobs()} == {"j1", "j2"}


@pytest.mark.asyncio
async def test_an_expired_malformed_claim_marker_is_reclaimed_and_rewritten(
    tmp_path: Path,
) -> None:
    queue, _ = _queue(tmp_path)
    marker, _ = await _claimed_job(queue, "j1", "w1")
    marker.write_bytes(b"[" * 100_000)
    past = time.time() - 10_000
    os.utime(marker, (past, past))
    again = await queue.claim(worker_id="w2")
    assert again is not None and again.job_id == "j1"
    written = json.loads(marker.read_text(encoding="utf-8"))
    assert written["worker_id"] == "w2"
    assert written["lease_token"] == again.lease_token
    assert again.lease_token is not None
    await queue.complete(
        "j1", succeeded=True, worker_id="w2", lease_token=again.lease_token
    )


@pytest.mark.asyncio
async def test_a_claim_marker_that_is_a_symbolic_link_is_refused(
    tmp_path: Path,
) -> None:
    queue, _ = _queue(tmp_path)
    marker, token = await _claimed_job(queue, "j1", "w")
    planted = tmp_path / "planted.claim"
    planted.write_text(marker.read_text(encoding="utf-8"), encoding="utf-8")
    marker.unlink()
    marker.symlink_to(planted)
    with pytest.raises(ConfigurationError, match="corrupt claim marker"):
        await queue.renew("j1", worker_id="w", lease_token=token)
