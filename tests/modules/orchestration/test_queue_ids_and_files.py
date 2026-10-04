"""The work queue's id alphabet and the job files it cannot read."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import pytest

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


def test_job_ids_share_the_session_id_alphabet(tmp_path: Path) -> None:
    queue, _ = _queue(tmp_path)
    assert queue.enqueue({}, job_id="job.v1").job_id == "job.v1"
    for refused in ("x" * 129, ".x", "a/b"):
        with pytest.raises(ConfigurationError):
            queue.enqueue({}, job_id=refused)


def test_a_129_character_pending_job_is_quarantined_and_the_next_claimed(
    tmp_path: Path,
) -> None:
    queue, quarantined = _queue(tmp_path)
    long_id = "j" * 129
    _place(tmp_path, "pending", long_id, _job(long_id))
    queue.enqueue({"goal": "x"}, job_id="next-job")

    claimed = queue.claim(worker_id="w")

    assert claimed is not None and claimed.job_id == "next-job"
    assert [event.job_id for event in quarantined] == [long_id]
    targets = [p.name for p in (tmp_path / "q" / "corrupt").glob("*.json")]
    assert len(targets) == 1 and long_id not in targets[0]
    assert any(f"{long_id}.json" in note for note in _reason_notes(tmp_path))


def test_quarantining_a_250_character_stem_keeps_the_file(tmp_path: Path) -> None:
    queue, quarantined = _queue(tmp_path)
    long_id = "k" * 250
    _place(tmp_path, "pending", long_id, _job(long_id))

    assert queue.claim(worker_id="w") is None

    assert len(quarantined) == 1
    assert len(list((tmp_path / "q" / "corrupt").glob("*.json"))) == 1


def test_an_expired_claimed_150_character_job_is_quarantined(tmp_path: Path) -> None:
    queue, quarantined = _queue(tmp_path)
    long_id = "c" * 150
    _place(tmp_path, "claimed", long_id, _job(long_id, status="claimed", attempt=1))
    marker = tmp_path / "q" / "claimed" / f"{long_id}.claim"
    marker.write_text(json.dumps({"worker_id": "gone"}), encoding="utf-8")
    old = time.time() - 3600
    os.utime(marker, (old, old))
    queue.enqueue({"goal": "x"}, job_id="next-job")

    claimed = queue.claim(worker_id="w")

    assert claimed is not None and claimed.job_id == "next-job"
    assert not marker.exists()
    assert [event.job_id for event in quarantined] == [long_id]


def test_a_150_character_succeeded_job_in_done_is_omitted_by_list_jobs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    queue, quarantined = _queue(tmp_path)
    long_id = "d" * 150
    finished = _place(
        tmp_path, "done", long_id, _job(long_id, status="succeeded", attempt=1)
    )
    queue.enqueue({"goal": "x"}, job_id="other")
    caplog.set_level(logging.WARNING)

    assert [job.job_id for job in queue.list_jobs()] == ["other"]

    assert finished.exists()
    assert quarantined == []
    assert any(
        f"{long_id}.json" in r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING
    )


@pytest.mark.parametrize(
    "document",
    [b'{"job_id": "bad\xff"}', _job("bad", lineage=5)],
    ids=["not-utf8", "lineage-not-a-list"],
)
def test_a_job_file_the_record_cannot_be_built_from_is_quarantined(
    tmp_path: Path, document: Any
) -> None:
    queue, quarantined = _queue(tmp_path)
    _place(tmp_path, "pending", "bad", document)
    queue.enqueue({"goal": "x"}, job_id="next-job")

    claimed = queue.claim(worker_id="w")

    assert claimed is not None and claimed.job_id == "next-job"
    assert [event.job_id for event in quarantined] == ["bad"]
    assert [job.job_id for job in queue.list_jobs()] == ["next-job"]


def test_an_overflowing_attempt_or_back_off_is_quarantined(tmp_path: Path) -> None:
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
    queue.enqueue({"goal": "x"}, job_id="next-job")

    claimed = queue.claim(worker_id="w")

    assert claimed is not None and claimed.job_id == "next-job"
    assert sorted(event.job_id for event in quarantined) == ["a-attempt", "b-backoff"]
    assert [job.job_id for job in queue.list_jobs()] == ["next-job"]
