# <NOT_REVIEWED>
# tests/core/test_posix_file_lock.py
"""The cross-process lock file is opened without following a symbolic link."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from fairlib.core.budget import CostBudget, CostRates
from fairlib.core.errors import ConfigurationError
from fairlib.core.file_cost_ledger import FileCostLedger
from fairlib.core.types import JobRecord
from fairlib.modules.orchestration import FileJobStore

pytest.importorskip("fcntl")


def _ledger_user(root: Path) -> tuple[Path, object]:
    ledger = root / "day.json"
    budget = CostBudget(
        day_usd_ceiling=10.0,
        pricing=CostRates(usd_per_prompt_token=0.001),
        ledger=FileCostLedger(ledger),
    )
    return ledger.with_suffix(".json.lock"), lambda: asyncio.run(
        budget.reserve_before_call(0.1)
    )


def _job_store_user(root: Path) -> tuple[Path, object]:
    store = FileJobStore(root / "q")
    return root / "q" / ".jobs.lock", lambda: asyncio.run(
        store.add(JobRecord(job_id="j", payload={"goal": "x"}))
    )


@pytest.mark.parametrize(
    "user", [_ledger_user, _job_store_user], ids=["ledger", "job-store"]
)
def test_the_lock_open_refuses_a_planted_symlink(tmp_path: Path, user) -> None:
    lock_path, use = user(tmp_path)
    target = tmp_path / "victim"
    lock_path.unlink(missing_ok=True)
    lock_path.symlink_to(target)
    with pytest.raises(ConfigurationError, match="symbolic link"):
        use()
    assert not target.exists()
    assert lock_path.is_symlink()


def test_an_interrupted_wait_closes_the_lock_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A BaseException in the wait loop leaves no descriptor open."""
    import fcntl
    import os

    from fairlib.core import posix_file_lock as module

    lock_path = tmp_path / "x.lock"
    opened: list[int] = []
    real_open = os.open

    def recording_open(*args: object, **kwargs: object) -> int:
        fd = real_open(*args, **kwargs)  # type: ignore[arg-type]
        opened.append(fd)
        return fd

    def busy(fd: int, operation: int) -> None:
        raise BlockingIOError

    def interrupted(seconds: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(module.os, "open", recording_open)
    monkeypatch.setattr(fcntl, "flock", busy)
    monkeypatch.setattr(module.time, "sleep", interrupted)
    lock = module.PosixFileLock(lock_path, timeout_s=5.0)
    with pytest.raises(KeyboardInterrupt):
        lock.__enter__()
    (fd,) = opened
    with pytest.raises(OSError):
        os.fstat(fd)
    assert lock._handle is None
