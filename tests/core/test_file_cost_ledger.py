# <NOT_REVIEWED>
# tests/core/test_file_cost_ledger.py
"""FileCostLedger through its three public members: spent, reserve and apply."""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import math
import os
import subprocess
import sys
import threading
import time
from itertools import count
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterator, List

import pytest

import fairlib.core.file_cost_ledger as ledger_module
import fairlib.core.persistence as persistence_module
import fairlib.core.posix_file_lock as lock_module
from fairlib.conformance import CheckStatus, check_conformance
from fairlib.conformance.cost_ledgers import CostLedgerCase
from fairlib.core.budget import CostBudget, CostRates, utc_day_key
from fairlib.core.errors import ConfigurationError, DayLedgerBusyError
from fairlib.core.file_cost_ledger import FileCostLedger
from fairlib.core.interfaces.cost_ledger import AbstractCostLedger
from tests.core.ledger_gate import gated_ledger_write, reached_the_lock_wait

fcntl = pytest.importorskip("fcntl")

_DAY = "2026-11-01"
_NEXT_DAY = "2026-11-02"
# The longest a call under test may take; the shipped flock wait is 30 s.
_BOUND_S = 10.0
# The longest a test may take to run many fsynced writes in series, which takes
# seconds on a machine under fsync load. It catches a hang and says nothing of speed.
_SERIES_BOUND_S = 240.0
_REPOSITORY = Path(__file__).resolve().parents[2]


async def _bounded(call: Awaitable[Any]) -> Any:
    """Await a ledger call, failing the test rather than waiting without end."""
    return await asyncio.wait_for(call, _BOUND_S)


class _Peer:
    """Another open file description on the flock, as another process would hold it."""

    def __init__(self, path: Path) -> None:
        self._lock_path = path.with_name(path.name + ".lock")

    def __enter__(self) -> "_Peer":
        self._handle = self._lock_path.open("a+", encoding="utf-8")
        fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return self

    def __exit__(self, *args: object) -> None:
        self.release()

    def release(self) -> None:
        if not self._handle.closed:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            self._handle.close()


def _short_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ledger_module._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 0.05)


def _side_directory(path: Path) -> Path:
    return path.with_name(path.name + ".deferred")


def _side_names(path: Path) -> list[str]:
    side = _side_directory(path)
    return sorted(item.name for item in side.glob("*.json")) if side.is_dir() else []


def _document(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _a_write_fails(path: Path, monkeypatch: pytest.MonkeyPatch, *, side: bool) -> None:
    """Every write of the ledger fails, and with side so does every side file."""
    real = ledger_module.write_text_atomic

    def fails(target: Any, text: str, **kwargs: Any) -> Path:
        if Path(target) == path or side:
            raise OSError(errno.ENOSPC, "no space left on device")
        return real(target, text, **kwargs)

    monkeypatch.setattr(ledger_module, "write_text_atomic", fails)


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "day.json"


@pytest.fixture
def ledger(path: Path) -> FileCostLedger:
    return FileCostLedger(path)


def test_it_is_the_contract_and_its_constructor_touches_no_file(tmp_path: Path) -> None:
    path = tmp_path / "missing" / "day.json"
    assert isinstance(FileCostLedger(path), AbstractCostLedger)
    assert not path.parent.exists()


@pytest.mark.parametrize("bad", [None, 5, b"day.json", "", ".", "/", "a\0b.json"])
def test_a_path_that_is_no_path_is_refused(bad: Any) -> None:
    with pytest.raises(ConfigurationError, match="path"):
        FileCostLedger(bad)


@pytest.fixture
def busy_file_ledgers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Make a FileCostLedger whose flock a peer holds, as another process would."""
    _short_wait(monkeypatch)
    peers: List[_Peer] = []
    numbers = count()

    def make() -> FileCostLedger:
        path = tmp_path / f"busy-{next(numbers)}.json"
        peer = _Peer(path)
        peer.__enter__()
        peers.append(peer)
        return FileCostLedger(path)

    yield make
    for peer in peers:
        peer.release()


def test_a_file_ledger_conforms_and_a_busy_flock_refuses_for_real(
    tmp_path: Path, busy_file_ledgers: Any
) -> None:
    numbers = count()

    def fresh() -> FileCostLedger:
        return FileCostLedger(tmp_path / f"ledger-{next(numbers)}.json")

    case = CostLedgerCase(make=fresh, make_unavailable=busy_file_ledgers)
    report = asyncio.run(asyncio.wait_for(check_conformance(case), 120.0))

    assert report.subject == "FileCostLedger"
    assert report.ok, report.render()
    assert not report.not_observed, report.render()
    unavailable = next(
        finding
        for finding in report.findings
        if finding.check == "refuses_while_unavailable"
    )
    assert unavailable.status is CheckStatus.PASSED


@pytest.mark.asyncio
async def test_a_path_may_be_text_and_its_directory_is_made_on_the_first_write(
    tmp_path: Path,
) -> None:
    path = tmp_path / "missing" / "day.json"
    ledger = FileCostLedger(str(path))
    assert await _bounded(ledger.spent(_DAY)) == 0.0
    assert not path.parent.exists()
    assert await _bounded(ledger.reserve(_DAY, 1.0, 0.0)) == 1.0
    assert _document(path)[_DAY] == 1.0


@pytest.mark.asyncio
async def test_a_day_never_written_totals_zero_and_a_read_creates_nothing(
    ledger: FileCostLedger, path: Path
) -> None:
    assert await _bounded(ledger.spent(_DAY)) == 0.0
    assert list(path.parent.iterdir()) == []


@pytest.mark.asyncio
async def test_reserve_goes_up_to_the_ceiling_and_changes_nothing_over_it(
    ledger: FileCostLedger, path: Path
) -> None:
    assert await _bounded(ledger.reserve(_DAY, 2.0, 5.0)) == 2.0
    assert await _bounded(ledger.reserve(_DAY, 3.0, 5.0)) == 5.0
    written = path.read_bytes()
    assert await _bounded(ledger.reserve(_DAY, 0.5, 5.0)) is None
    assert path.read_bytes() == written
    assert await _bounded(ledger.spent(_DAY)) == 5.0


@pytest.mark.asyncio
async def test_a_ceiling_of_zero_is_none(ledger: FileCostLedger) -> None:
    assert await _bounded(ledger.reserve(_DAY, 1e6, 0.0)) == 1e6
    assert await _bounded(ledger.reserve(_DAY, 1e6, 0)) == 2e6


@pytest.mark.asyncio
async def test_reserves_racing_for_a_ceiling_never_pass_it(
    ledger: FileCostLedger,
) -> None:
    answers = await _bounded(
        asyncio.gather(*(ledger.reserve(_DAY, 1.0, 5.0) for _ in range(12)))
    )
    assert sorted(answer for answer in answers if answer is not None) == [
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
    ]
    assert await _bounded(ledger.spent(_DAY)) == 5.0


@pytest.mark.asyncio
async def test_two_instances_on_one_path_share_one_total_and_one_lane(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    threads: list[threading.Thread] = []
    real = ledger_module.write_text_atomic

    def recording(target: Any, text: str, **kwargs: Any) -> Path:
        threads.append(threading.current_thread())
        return real(target, text, **kwargs)

    monkeypatch.setattr(ledger_module, "write_text_atomic", recording)
    first, second = FileCostLedger(path), FileCostLedger(path)
    assert await _bounded(first.reserve(_DAY, 1.0, 0.0)) == 1.0
    assert await _bounded(second.reserve(_DAY, 1.0, 0.0)) == 2.0
    assert await _bounded(first.spent(_DAY)) == 2.0
    assert await _bounded(second.apply({_DAY: 1.0})) == {_DAY: 3.0}
    assert await _bounded(first.spent(_DAY)) == 3.0
    assert len(threads) == 3
    assert len(set(threads)) == 1
    assert threads[0] is not threading.current_thread()


@pytest.mark.asyncio
async def test_apply_never_takes_a_day_below_zero(ledger: FileCostLedger) -> None:
    assert await _bounded(ledger.apply({_DAY: 2.0})) == {_DAY: 2.0}
    assert await _bounded(ledger.apply({_DAY: -5.0})) == {_DAY: 0.0}
    assert await _bounded(ledger.spent(_DAY)) == 0.0


@pytest.mark.asyncio
async def test_apply_moves_several_days_in_one_write(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert await _bounded(ledger.apply({_DAY: 3.0})) == {_DAY: 3.0}
    assert _document(path)["seq"] == 1
    writes: list[Any] = []
    real = ledger_module.write_text_atomic

    def counting(target: Any, text: str, **kwargs: Any) -> Path:
        writes.append(target)
        return real(target, text, **kwargs)

    monkeypatch.setattr(ledger_module, "write_text_atomic", counting)
    answer = await _bounded(ledger.apply({_DAY: -1.0, _NEXT_DAY: 4.0}))
    assert answer == {_DAY: 2.0, _NEXT_DAY: 4.0}
    assert writes == [path]
    assert _document(path) == {_DAY: 2.0, _NEXT_DAY: 4.0, "seq": 2}


@pytest.mark.asyncio
async def test_an_empty_apply_changes_nothing_and_answers_empty(
    ledger: FileCostLedger, path: Path
) -> None:
    assert await _bounded(ledger.apply({})) == {}
    assert list(path.parent.iterdir()) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("day", ["seq", "folded", "", "2026-1-1", 20261101, None])
async def test_a_day_that_is_no_date_is_refused_by_every_member(
    ledger: FileCostLedger, path: Path, day: Any
) -> None:
    with pytest.raises(ConfigurationError):
        await _bounded(ledger.spent(day))
    with pytest.raises(ConfigurationError):
        await _bounded(ledger.reserve(day, 1.0, 0.0))
    with pytest.raises(ConfigurationError):
        await _bounded(ledger.apply({day: 1.0}))
    assert list(path.parent.iterdir()) == []


@pytest.mark.asyncio
async def test_a_total_too_large_to_store_is_refused_and_the_file_stays_readable(
    ledger: FileCostLedger, path: Path
) -> None:
    assert await _bounded(ledger.apply({_DAY: 1e308})) == {_DAY: 1e308}
    written = path.read_bytes()
    with pytest.raises(ConfigurationError, match="cannot be stored"):
        await _bounded(ledger.reserve(_DAY, 1e308, 0.0))
    with pytest.raises(ConfigurationError, match="cannot be stored"):
        await _bounded(ledger.apply({_DAY: 1e308}))
    assert path.read_bytes() == written
    assert await _bounded(ledger.spent(_DAY)) == 1e308
    assert await _bounded(ledger.reserve(_DAY, 1e308, 1e308)) is None


@pytest.mark.parametrize("ceiling", [0.0, 100.0], ids=["no_ceiling", "a_ceiling"])
@pytest.mark.parametrize("usd", [-5.0, math.nan], ids=["negative", "nan"])
@pytest.mark.asyncio
async def test_a_reserve_never_stores_a_total_it_would_refuse_to_read(
    ledger: FileCostLedger, path: Path, usd: float, ceiling: float
) -> None:
    await _bounded(ledger.apply({_DAY: 1.0}))
    written = path.read_bytes()

    with pytest.raises(ConfigurationError, match="cannot be stored"):
        await _bounded(ledger.reserve(_DAY, usd, ceiling))

    assert path.read_bytes() == written
    assert await _bounded(ledger.spent(_DAY)) == 1.0


@pytest.mark.asyncio
async def test_a_reserve_on_a_new_ledger_writes_no_file_for_a_negative_total(
    ledger: FileCostLedger, path: Path
) -> None:
    with pytest.raises(ConfigurationError, match="cannot be stored"):
        await _bounded(ledger.reserve(_DAY, -5.0, 0.0))

    assert not path.exists()
    assert await _bounded(ledger.spent(_DAY)) == 0.0


@pytest.mark.parametrize(
    "delta", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "minus_inf"]
)
@pytest.mark.asyncio
async def test_an_apply_of_no_finite_total_keeps_the_day(
    ledger: FileCostLedger, path: Path, delta: float
) -> None:
    await _bounded(ledger.apply({_DAY: 1.0}))
    written = path.read_bytes()

    with pytest.raises(ConfigurationError, match="cannot be stored"):
        await _bounded(ledger.apply({_NEXT_DAY: 2.0, _DAY: delta}))

    assert path.read_bytes() == written
    assert await _bounded(ledger.spent(_DAY)) == 1.0
    assert await _bounded(ledger.spent(_NEXT_DAY)) == 0.0


@pytest.mark.asyncio
async def test_an_apply_below_the_day_still_lands_at_zero(
    ledger: FileCostLedger,
) -> None:
    await _bounded(ledger.apply({_DAY: 1.0}))

    assert await _bounded(ledger.apply({_DAY: -5.0})) == {_DAY: 0.0}
    assert await _bounded(ledger.spent(_DAY)) == 0.0


@pytest.mark.parametrize(
    "delta", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "minus_inf"]
)
@pytest.mark.asyncio
async def test_a_busy_apply_writes_no_side_file_it_would_refuse_to_fold(
    ledger: FileCostLedger,
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
    delta: float,
) -> None:
    await _bounded(ledger.apply({_DAY: 1.0}))
    _short_wait(monkeypatch)

    with _Peer(path):
        with pytest.raises(ConfigurationError, match="cannot be stored"):
            await _bounded(ledger.apply({_DAY: delta}))

    assert not any(_side_directory(path).glob("*.json"))
    assert await _bounded(ledger.apply({_DAY: 1.0})) == {_DAY: 2.0}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored",
    [
        "not json",
        "[1.0]",
        json.dumps({_DAY: "one"}),
        json.dumps({_DAY: -1.0}),
        json.dumps({_DAY: 1.0, "seq": -1}),
        json.dumps({_DAY: 1.0, "folded": "no"}),
    ],
)
async def test_a_stored_file_that_cannot_be_trusted_is_refused_by_every_member(
    ledger: FileCostLedger, path: Path, stored: str
) -> None:
    path.write_text(stored, encoding="utf-8")
    with pytest.raises(ConfigurationError):
        await _bounded(ledger.spent(_DAY))
    with pytest.raises(ConfigurationError):
        await _bounded(ledger.reserve(_DAY, 1.0, 0.0))
    with pytest.raises(ConfigurationError):
        await _bounded(ledger.apply({_DAY: 1.0}))
    assert path.read_text(encoding="utf-8") == stored
    assert _side_names(path) == []


@pytest.mark.asyncio
async def test_a_ledger_that_is_a_symbolic_link_is_refused_and_its_target_stands(
    ledger: FileCostLedger, path: Path, tmp_path: Path
) -> None:
    target = tmp_path / "elsewhere.json"
    target.write_text(json.dumps({_DAY: 1.0}), encoding="utf-8")
    path.symlink_to(target)
    with pytest.raises(ConfigurationError):
        await _bounded(ledger.spent(_DAY))
    with pytest.raises(ConfigurationError):
        await _bounded(ledger.reserve(_DAY, 1.0, 0.0))
    with pytest.raises(ConfigurationError):
        await _bounded(ledger.apply({_DAY: 1.0}))
    assert _document(target) == {_DAY: 1.0}
    assert path.is_symlink()


@pytest.mark.asyncio
async def test_a_lock_file_that_is_a_symbolic_link_is_refused_on_a_write(
    ledger: FileCostLedger, path: Path, tmp_path: Path
) -> None:
    target = tmp_path / "elsewhere"
    path.with_name(path.name + ".lock").symlink_to(target)
    with pytest.raises(ConfigurationError, match="symbolic link"):
        await _bounded(ledger.reserve(_DAY, 1.0, 0.0))
    with pytest.raises(ConfigurationError, match="symbolic link"):
        await _bounded(ledger.apply({_DAY: 1.0}))
    assert not target.exists()
    assert not path.exists()


@pytest.mark.asyncio
async def test_a_side_directory_that_is_a_symbolic_link_is_refused_by_every_member(
    ledger: FileCostLedger, path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "elsewhere"
    target.mkdir()
    _side_directory(path).symlink_to(target)
    _short_wait(monkeypatch)
    with pytest.raises(ConfigurationError, match="symbolic link"):
        await _bounded(ledger.spent(_DAY))
    with pytest.raises(ConfigurationError, match="symbolic link"):
        await _bounded(ledger.reserve(_DAY, 1.0, 0.0))
    with pytest.raises(ConfigurationError, match="symbolic link"):
        await _bounded(ledger.apply({_DAY: 1.0}))
    with _Peer(path), pytest.raises(ConfigurationError, match="symbolic link"):
        await _bounded(ledger.apply({_DAY: 1.0}))
    assert list(target.iterdir()) == []


@pytest.mark.asyncio
async def test_a_corrupt_side_file_is_refused_by_every_member(
    ledger: FileCostLedger, path: Path
) -> None:
    assert await _bounded(ledger.apply({_DAY: 1.0})) == {_DAY: 1.0}
    side = _side_directory(path)
    side.mkdir()
    (side / f"{'a' * 32}.json").write_text("not json", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        await _bounded(ledger.spent(_DAY))
    with pytest.raises(ConfigurationError):
        await _bounded(ledger.reserve(_DAY, 1.0, 0.0))
    with pytest.raises(ConfigurationError):
        await _bounded(ledger.apply({_DAY: 1.0}))
    assert _document(path)[_DAY] == 1.0


@pytest.mark.asyncio
async def test_a_busy_flock_sends_apply_to_side_files_that_spent_counts_and_a_write_folds_once(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _short_wait(monkeypatch)
    assert await _bounded(ledger.apply({_DAY: 1.0})) == {_DAY: 1.0}
    with _Peer(path):
        assert await _bounded(ledger.apply({_DAY: 2.0, _NEXT_DAY: 5.0})) == {
            _DAY: 3.0,
            _NEXT_DAY: 5.0,
        }
        assert await _bounded(ledger.apply({_DAY: -1.0})) == {_DAY: 2.0}
        assert await _bounded(ledger.spent(_DAY)) == 2.0
        assert await _bounded(ledger.spent(_NEXT_DAY)) == 5.0
        assert len(_side_names(path)) == 2
        assert _document(path)[_DAY] == 1.0
    assert await _bounded(ledger.reserve(_DAY, 1.0, 0.0)) == 3.0
    assert _side_names(path) == []
    assert await _bounded(ledger.apply({_DAY: 1.0})) == {_DAY: 4.0}
    assert await _bounded(ledger.spent(_DAY)) == 4.0
    assert await _bounded(ledger.spent(_NEXT_DAY)) == 5.0


@pytest.mark.asyncio
async def test_a_refused_reserve_still_folds_what_it_found(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _short_wait(monkeypatch)
    with _Peer(path):
        await _bounded(ledger.apply({_DAY: 3.0}))
    assert await _bounded(ledger.reserve(_DAY, 1.0, 3.5)) is None
    assert _side_names(path) == []
    assert _document(path)[_DAY] == 3.0


@pytest.mark.asyncio
async def test_a_side_file_left_after_its_fold_is_never_counted_twice(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _short_wait(monkeypatch)
    with _Peer(path):
        await _bounded(ledger.apply({_DAY: 2.0}))
    with monkeypatch.context() as crashed:
        crashed.setattr(ledger_module, "_remove_folded_side_files", lambda *_: None)
        assert await _bounded(ledger.apply({_DAY: 1.0})) == {_DAY: 3.0}
    assert len(_side_names(path)) == 1
    assert await _bounded(ledger.spent(_DAY)) == 3.0
    assert await _bounded(ledger.apply({_DAY: 1.0})) == {_DAY: 4.0}
    assert _side_names(path) == []
    assert await _bounded(ledger.spent(_DAY)) == 4.0


@pytest.mark.asyncio
async def test_a_write_that_fails_sends_apply_to_a_side_file(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as failing:
        _a_write_fails(path, failing, side=False)
        assert await _bounded(ledger.apply({_DAY: 1.0})) == {_DAY: 1.0}
    assert len(_side_names(path)) == 1
    assert not path.exists()
    assert await _bounded(ledger.apply({_DAY: 1.0})) == {_DAY: 2.0}


@pytest.mark.asyncio
async def test_a_side_file_that_cannot_be_written_is_busy_with_nothing_written(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _bounded(ledger.apply({_DAY: 1.0}))
    written = path.read_bytes()
    _a_write_fails(path, monkeypatch, side=True)
    with pytest.raises(DayLedgerBusyError):
        await _bounded(ledger.apply({_DAY: 1.0}))
    assert path.read_bytes() == written
    assert _side_names(path) == []
    assert await _bounded(ledger.spent(_DAY)) == 1.0


@pytest.mark.asyncio
async def test_a_ledger_that_cannot_be_trusted_under_a_busy_flock_writes_no_side_file(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _short_wait(monkeypatch)
    path.write_text("not json", encoding="utf-8")
    with _Peer(path), pytest.raises(ConfigurationError):
        await _bounded(ledger.apply({_DAY: 1.0}))
    assert _side_names(path) == []


@pytest.mark.asyncio
async def test_a_side_file_written_gives_an_answer_though_the_read_after_it_fails(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _bounded(ledger.apply({_DAY: 1.0}))
    _a_write_fails(path, monkeypatch, side=False)
    real = ledger_module._write_side_file

    def a_peer_plants_a_corrupt_file(target: Path, deltas: dict[str, float]) -> None:
        real(target, deltas)
        (_side_directory(path) / f"{'a' * 32}.json").write_text("{", encoding="utf-8")

    monkeypatch.setattr(ledger_module, "_write_side_file", a_peer_plants_a_corrupt_file)
    assert await _bounded(ledger.apply({_DAY: 2.0})) == {_DAY: 3.0}
    with pytest.raises(ConfigurationError):
        await _bounded(ledger.spent(_DAY))


@pytest.mark.asyncio
async def test_reserve_on_a_busy_flock_is_busy_with_nothing_held(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _short_wait(monkeypatch)
    with _Peer(path), pytest.raises(DayLedgerBusyError):
        await _bounded(ledger.reserve(_DAY, 1.0, 0.0))
    assert await _bounded(ledger.spent(_DAY)) == 0.0
    assert _side_names(path) == []


@pytest.mark.asyncio
async def test_reserve_on_a_write_that_fails_is_busy_with_nothing_held(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _bounded(ledger.apply({_DAY: 1.0}))
    written = path.read_bytes()
    with monkeypatch.context() as failing:
        _a_write_fails(path, failing, side=True)
        with pytest.raises(DayLedgerBusyError):
            await _bounded(ledger.reserve(_DAY, 1.0, 0.0))
    assert path.read_bytes() == written
    assert await _bounded(ledger.spent(_DAY)) == 1.0


@pytest.mark.asyncio
async def test_a_read_that_cannot_list_the_side_files_is_refused_typed(
    ledger: FileCostLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fails(path: Path) -> dict[str, dict[str, float]]:
        raise PermissionError(errno.EACCES, "permission denied")

    monkeypatch.setattr(ledger_module, "_read_side_files", fails)
    with pytest.raises(ConfigurationError, match="unreadable"):
        await _bounded(ledger.spent(_DAY))


@pytest.mark.asyncio
async def test_spent_answers_at_once_while_a_peer_holds_the_flock_or_a_write_is_running(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _bounded(ledger.apply({_DAY: 1.0}))
    with _Peer(path):
        assert await _bounded(ledger.spent(_DAY)) == 1.0
    entered, proceed = gated_ledger_write(monkeypatch)
    held = asyncio.create_task(ledger.apply({_DAY: 1.0}))
    try:
        assert await asyncio.to_thread(entered.wait, _BOUND_S)
        assert await _bounded(ledger.spent(_DAY)) == 1.0
        assert not held.done()
    finally:
        proceed.set()
    assert await _bounded(held) == {_DAY: 2.0}


@pytest.mark.asyncio
async def test_a_read_crossed_by_a_write_every_time_answers_the_bound_and_warns(
    ledger: FileCostLedger,
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    path.write_text(json.dumps({_DAY: 5.0, "seq": 1}), encoding="utf-8")
    ledger_module._write_side_file(path, {_DAY: 1.0})
    ledger_module._write_side_file(path, {_DAY: -2.0})
    real = ledger_module._read_side_files

    def a_commit_lands_each_time(target: Path) -> dict[str, dict[str, float]]:
        seen = real(target)
        document = _document(path)
        document["seq"] += 1
        path.write_text(json.dumps(document), encoding="utf-8")
        return seen

    monkeypatch.setattr(ledger_module, "_read_side_files", a_commit_lands_each_time)
    with caplog.at_level(logging.WARNING, logger=ledger_module.__name__):
        assert await _bounded(ledger.spent(_DAY)) == pytest.approx(6.0)
    assert "upper bound" in caplog.text


@pytest.mark.asyncio
async def test_a_wait_that_runs_out_is_paid_once_by_the_calls_queued_behind_it(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ledger_module._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 0.3)
    waits: list[bool] = []
    real = ledger_module._DayLedgerFileLock.__init__

    def recording(lock: Any, ledger_path: Path, **kwargs: Any) -> None:
        waits.append(kwargs["wait"])
        real(lock, ledger_path, **kwargs)

    monkeypatch.setattr(ledger_module._DayLedgerFileLock, "__init__", recording)
    other = FileCostLedger(path)
    with _Peer(path):
        answers = await _bounded(
            asyncio.gather(
                ledger.reserve(_DAY, 1.0, 0.0),
                other.reserve(_DAY, 1.0, 0.0),
                ledger.reserve(_DAY, 1.0, 0.0),
                return_exceptions=True,
            )
        )
        assert [type(answer) for answer in answers] == [DayLedgerBusyError] * 3
        assert waits == [True, False, False]
        # A call queued after the wait ran out waits in full.
        with pytest.raises(DayLedgerBusyError, match="within"):
            await _bounded(ledger.reserve(_DAY, 1.0, 0.0))
        assert waits == [True, False, False, True]


class _CountsCallsInFlight:
    """Sets reached once this many ledger calls have been queued on their lane."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, expected: int) -> None:
        self.reached = threading.Event()
        lock = threading.Lock()
        queued = 0
        real = FileCostLedger._on_lane

        async def counted(ledger: FileCostLedger, step: Callable[[], Any]) -> Any:
            nonlocal queued
            call = asyncio.ensure_future(real(ledger, step))
            # The coroutine runs up to its wait on the lane's future before this returns.
            await asyncio.sleep(0)
            with lock:
                queued += 1
                if queued == expected:
                    self.reached.set()
            return await call

        monkeypatch.setattr(FileCostLedger, "_on_lane", counted)


def test_two_event_loops_overlap_and_lose_no_update(
    ledger: FileCostLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, proceed = gated_ledger_write(monkeypatch, hold_seconds=_SERIES_BOUND_S)
    calls_per_loop = 12
    answers: list[Any] = []
    overlapped: list[bool] = []
    failures: list[BaseException] = []
    in_flight = _CountsCallsInFlight(monkeypatch, 2 * calls_per_loop)

    async def calls() -> list[Any]:
        return await asyncio.gather(
            *(
                ledger.reserve(_DAY, 1.0, 0.0)
                if index % 2
                else ledger.apply({_DAY: 1.0})
                for index in range(calls_per_loop)
            )
        )

    async def first_loop() -> None:
        answers.extend(await asyncio.wait_for(calls(), _SERIES_BOUND_S))

    async def second_loop() -> None:
        assert await asyncio.to_thread(entered.wait, _SERIES_BOUND_S)
        # The first loop's write is held open until every call of both loops is on
        # its way to the one lane, so no call of this loop can have finished.
        running = asyncio.create_task(calls())
        assert await asyncio.to_thread(in_flight.reached.wait, _SERIES_BOUND_S)
        overlapped.append(not running.done())
        proceed.set()
        answers.extend(await asyncio.wait_for(running, _SERIES_BOUND_S))

    def run(main: Callable[[], Any]) -> None:
        try:
            asyncio.run(main())
        except BaseException as exc:  # noqa: BLE001 - reported on the test's thread
            failures.append(exc)

    threads = [
        threading.Thread(target=run, args=(first_loop,), daemon=True),
        threading.Thread(target=run, args=(second_loop,), daemon=True),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(2 * _SERIES_BOUND_S)
    proceed.set()
    assert not any(thread.is_alive() for thread in threads)
    assert failures == []
    assert overlapped == [True]
    # Each answer names its own write: a lost update would repeat a total.
    totals = [
        answer[_DAY] if isinstance(answer, dict) else answer for answer in answers
    ]
    assert sorted(totals) == [float(n + 1) for n in range(2 * calls_per_loop)]
    assert asyncio.run(_bounded(ledger.spent(_DAY))) == 2.0 * calls_per_loop


def test_processes_sharing_a_ledger_lose_no_update(path: Path) -> None:
    script = (
        "import asyncio, sys\n"
        "from fairlib.core.file_cost_ledger import FileCostLedger\n"
        "async def main():\n"
        "    ledger = FileCostLedger(sys.argv[1])\n"
        "    for _ in range(10):\n"
        f"        await ledger.reserve({_DAY!r}, 1.0, 0.0)\n"
        f"        await ledger.apply({{{_DAY!r}: 1.0}})\n"
        "asyncio.run(main())\n"
    )
    processes = [
        subprocess.Popen([sys.executable, "-c", script, str(path)], cwd=_REPOSITORY)
        for _ in range(2)
    ]
    for process in processes:
        assert process.wait(timeout=60) == 0
    assert _document(path)[_DAY] == 40.0


def test_a_forked_child_gets_its_own_lane(ledger: FileCostLedger, path: Path) -> None:
    asyncio.run(_bounded(ledger.apply({_DAY: 1.0})))
    # The parent's lane thread does not exist in the child: a child that kept
    # that lane would queue its call for a thread that never runs it.
    pid = os.fork()
    if pid == 0:  # pragma: no cover - runs in the child
        code = 1
        try:
            asyncio.run(_bounded(ledger.apply({_DAY: 1.0})))
            code = 0
        finally:
            os._exit(code)
    deadline = time.monotonic() + 2 * _BOUND_S
    status = None
    while time.monotonic() < deadline:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            break
        time.sleep(0.02)
    else:
        os.kill(pid, 9)
        os.waitpid(pid, 0)
        pytest.fail("the forked child waited on the parent's lane thread")
    assert status is not None and os.WEXITSTATUS(status) == 0
    assert _document(path)[_DAY] == 2.0


# The behaviour below ran on the budget's ledger path, and is the ledger's alone.
# A wait measured in wall-clock seconds on an idle CPU runs in the serial pass.


def _lock_path(path: Path) -> Path:
    return path.with_name(path.name + ".lock")


def _lock_is_free(path: Path) -> bool:
    with _lock_path(path).open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return True


def _unfolded(path: Path, day: str) -> float:
    """What the side files not yet folded hold for day."""
    side = _side_directory(path)
    if not side.is_dir():
        return 0.0
    recorded = set(_document(path).get("folded", [])) if path.exists() else set()
    return sum(
        json.loads(item.read_text(encoding="utf-8")).get(day, 0.0)
        for item in side.glob("*.json")
        if item.stem not in recorded
    )


def _total(path: Path) -> float:
    """The document's day values summed; its keys folded and seq are not days."""
    return sum(v for k, v in _document(path).items() if k not in ("folded", "seq"))


def _transact(ledger: FileCostLedger, day: str = _DAY) -> None:
    """One write by ledger that changes no day but folds what it finds."""
    asyncio.run(_bounded(ledger.apply({day: 0.0})))


def _reserve_outcome(ledger: FileCostLedger) -> Any:
    try:
        return asyncio.run(_bounded(ledger.reserve(_DAY, 0.01, 0.0)))
    except DayLedgerBusyError as exc:
        return exc


@pytest.fixture
def slow_fsync(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every fsync takes 30 ms longer, as on a loaded disk."""
    real = persistence_module.os.fsync

    def slowed(fd: int) -> None:
        time.sleep(0.03)
        real(fd)

    monkeypatch.setattr(persistence_module.os, "fsync", slowed)


@pytest.mark.serial
def test_the_directory_fsync_runs_after_the_ledger_lock_is_released(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock_free_at_sync: list[bool] = []
    real_sync = persistence_module._fsync_directory_confirmed

    def probing_sync(directory: Path) -> bool:
        if Path(directory) == path.parent:
            lock_free_at_sync.append(_lock_is_free(path))
        return real_sync(directory)

    monkeypatch.setattr(persistence_module, "_fsync_directory_confirmed", probing_sync)
    monkeypatch.setattr(ledger_module, "_fsync_directory_confirmed", probing_sync)

    asyncio.run(_bounded(ledger.reserve(_DAY, 0.2, 0.0)))
    asyncio.run(_bounded(ledger.apply({_DAY: 0.1})))

    assert lock_free_at_sync == [True, True]


@pytest.mark.serial
def test_steps_queued_behind_a_stuck_peer_cost_one_wait_not_one_each(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ledger_module._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 0.5)

    async def _queued() -> list[Any]:
        reserves = [ledger.reserve(_DAY, 0.01, 0.0) for _ in range(4)]
        applies = [ledger.apply({_DAY: 0.01}) for _ in range(2)]
        return await _bounded(
            asyncio.gather(*reserves, *applies, return_exceptions=True)
        )

    with _Peer(path):
        started = time.monotonic()
        outcomes = asyncio.run(_queued())
        elapsed = time.monotonic() - started

    assert [type(outcome) for outcome in outcomes] == [DayLedgerBusyError] * 4 + [
        dict
    ] * 2
    # One 0.5 s wait; six waits in turn would take 3 s.
    assert elapsed < 1.2
    assert not path.exists()
    assert _unfolded(path, _DAY) == pytest.approx(0.02)
    # The peer is gone: the next write takes the lock and lands what was deferred.
    asyncio.run(_bounded(ledger.apply({_DAY: 0.01})))
    assert _total(path) == pytest.approx(0.03)


@pytest.mark.serial
def test_a_wait_that_runs_out_fails_the_reserves_queued_behind_it_on_every_ledger_of_its_path(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ledger_module._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 0.5)
    first, second = FileCostLedger(path), FileCostLedger(path)
    outcomes: dict[str, tuple[float, Any]] = {}
    second_is_queued = threading.Event()
    in_the_wait = reached_the_lock_wait(monkeypatch, held_until=second_is_queued)
    lane = first._ledger_lane()
    submit = lane.executor.submit

    def submit_and_mark(*args: Any, **kwargs: Any) -> Any:
        submitted = submit(*args, **kwargs)
        if in_the_wait.is_set():
            second_is_queued.set()
        return submitted

    monkeypatch.setattr(lane.executor, "submit", submit_and_mark)

    def reserve(name: str, ledger: FileCostLedger) -> None:
        started = time.monotonic()
        outcome = _reserve_outcome(ledger)
        outcomes[name] = (time.monotonic() - started, outcome)

    async def waits_for_the_peer_and_then_takes_the_lock() -> Any:
        # Issued after the wait ran out, while the peer still holds the lock: this
        # reserve waits, where a queued step makes one try, and takes the lock once
        # the peer lets go. A longer wait keeps a slow machine from running it out.
        monkeypatch.setattr(
            ledger_module._DayLedgerFileLock, "_LOCK_TIMEOUT_S", _BOUND_S
        )
        in_the_wait.clear()
        call = asyncio.ensure_future(first.reserve(_DAY, 0.01, 0.0))
        assert await asyncio.to_thread(in_the_wait.wait, _BOUND_S)
        peer.release()
        return await _bounded(call)

    peer = _Peer(path).__enter__()
    try:
        waiting = threading.Thread(target=reserve, args=("first", first))
        waiting.start()
        assert in_the_wait.wait(_BOUND_S)
        queued = threading.Thread(target=reserve, args=("second", second))
        queued.start()
        waiting.join(_BOUND_S)
        queued.join(_BOUND_S)
        late = asyncio.run(waits_for_the_peer_and_then_takes_the_lock())
    finally:
        peer.release()

    first_waited, first_outcome = outcomes["first"]
    _, second_outcome = outcomes["second"]
    assert isinstance(first_outcome, DayLedgerBusyError)
    assert "within 0.50s" in str(first_outcome)
    assert first_waited >= 0.45
    # Queued at the gate during that wait: refused when it ran out, not after
    # a wait of its own.
    assert isinstance(second_outcome, DayLedgerBusyError)
    assert "while this call was queued" in str(second_outcome)
    # It says what is known: a wait ran out and the lock was busy on its one try.
    assert "a wait on this ledger ran out" in str(second_outcome)
    assert "the lock was busy on its one try" in str(second_outcome)
    assert "past the" not in str(second_outcome)
    assert late == pytest.approx(0.01)
    assert _total(path) == pytest.approx(0.01)


@pytest.mark.serial
def test_ledgers_in_one_process_never_meet_at_the_flock(
    path: Path, monkeypatch: pytest.MonkeyPatch, slow_fsync: None
) -> None:
    ledgers = [FileCostLedger(path) for _ in range(8)]
    busy_tries: list[int] = []
    errors: list[BaseException] = []
    real_flock = lock_module.fcntl.flock

    def counting_flock(fd: int, op: int) -> None:
        try:
            real_flock(fd, op)
        except BlockingIOError:
            busy_tries.append(op)
            raise

    monkeypatch.setattr(lock_module.fcntl, "flock", counting_flock)

    def charge(ledger: FileCostLedger) -> None:
        try:
            for _ in range(3):
                asyncio.run(_bounded(ledger.reserve(_DAY, 0.004, 0.0)))
                asyncio.run(_bounded(ledger.apply({_DAY: 0.006})))
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=charge, args=(ledger,)) for ledger in ledgers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)

    assert errors == []
    assert busy_tries == []
    assert _total(path) == pytest.approx(24 * 0.01)


class _FlappingPeer:
    """A peer process that holds the ledger lock until told, then frees it in turns."""

    def __init__(self, path: Path, *, hold: float, free: float) -> None:
        self._handle = _lock_path(path).open("a+", encoding="utf-8")
        fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        self._stop = threading.Event()
        self._flap = threading.Event()
        self._still_hold = 0.0
        self._thread = threading.Thread(target=self._run, args=(hold, free))
        self._thread.start()

    def flap_after(self, still_hold: float) -> None:
        """Keep the lock still_hold seconds more, then hold and free it in turns."""
        self._still_hold = still_hold
        self._flap.set()

    def _run(self, hold: float, free: float) -> None:
        fileno = self._handle.fileno()
        self._flap.wait()
        self._stop.wait(self._still_hold)
        while not self._stop.is_set():
            fcntl.flock(fileno, fcntl.LOCK_UN)
            time.sleep(free)
            fcntl.flock(fileno, fcntl.LOCK_EX)
            self._stop.wait(hold)
        fcntl.flock(fileno, fcntl.LOCK_UN)

    def stop(self) -> None:
        self._stop.set()
        self._flap.set()
        self._thread.join(_BOUND_S)
        self._handle.close()


@pytest.mark.serial
def test_reserves_issued_after_a_wait_ran_out_take_the_lock_from_a_busy_live_peer(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wait that ran out does not make the reserves issued after it try only once."""
    monkeypatch.setattr(ledger_module._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 0.6)
    asyncio.run(_bounded(ledger.apply({_DAY: 0.1})))
    # Holds the lock until the first reserve's wait has run out, 0.2 s past
    # it, then 0.1 s of every 0.2 s: each free window is five lock retries
    # long, so a reserve that waits takes the lock in the first one it meets.
    peer = _FlappingPeer(path, hold=0.1, free=0.1)
    outcomes: list[Any] = []
    waits: list[float] = []
    try:
        with pytest.raises(DayLedgerBusyError, match="within 0.60s"):
            asyncio.run(_bounded(ledger.reserve(_DAY, 0.01, 0.0)))
        peer.flap_after(0.2)
        for _ in range(8):
            started = time.monotonic()
            outcomes.append(_reserve_outcome(ledger))
            waits.append(time.monotonic() - started)
    finally:
        peer.stop()

    assert outcomes == [pytest.approx(0.1 + 0.01 * (n + 1)) for n in range(8)]
    # The first reserve after the wait ran out met the lock held and waited
    # for it rather than trying once; none waited its whole wait.
    assert waits[0] >= 0.15
    assert max(waits) < 0.6
    assert _total(path) == pytest.approx(0.18)


@pytest.mark.serial
def test_calls_from_three_loops_on_one_ledger_queued_behind_a_stuck_peer_cost_one_wait(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Calls queued on the path's thread behind a wait that runs out fail with it."""
    monkeypatch.setattr(ledger_module._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 0.4)
    asyncio.run(_bounded(ledger.apply({_DAY: 0.1})))
    outcomes: list[Any] = []

    def reserve() -> None:
        outcomes.append(_reserve_outcome(ledger))

    threads = [threading.Thread(target=reserve) for _ in range(3)]
    with _Peer(path):
        started = time.monotonic()
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(_BOUND_S)
        elapsed = time.monotonic() - started

    assert [type(outcome) for outcome in outcomes] == [DayLedgerBusyError] * 3
    # One 0.4 s wait; three in turn would take 1.2 s.
    assert elapsed < 0.9
    assert _total(path) == pytest.approx(0.1)


@pytest.mark.serial
def test_a_step_queued_after_a_wait_ran_out_waits_in_full_behind_a_step_that_tries_once(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a whole wait that runs out fails the steps queued during it."""
    monkeypatch.setattr(ledger_module._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 0.5)
    first, second, third = (
        FileCostLedger(path),
        FileCostLedger(path),
        FileCostLedger(path),
    )
    asyncio.run(_bounded(first.apply({_DAY: 0.1})))
    real_flock = lock_module.fcntl.flock
    real_init = ledger_module._DayLedgerFileLock.__init__
    waits: list[bool] = []

    def recording(lock: Any, ledger_path: Path, **kwargs: Any) -> None:
        waits.append(kwargs["wait"])
        real_init(lock, ledger_path, **kwargs)

    def slow_one_try(fd: int, op: int) -> None:
        # The second step's one try takes 0.3 s, so the third queues behind it.
        if waits == [True, False] and op & fcntl.LOCK_NB:
            waits.append(False)
            time.sleep(0.3)
        real_flock(fd, op)

    monkeypatch.setattr(ledger_module._DayLedgerFileLock, "__init__", recording)
    monkeypatch.setattr(lock_module.fcntl, "flock", slow_one_try)
    outcomes: dict[str, Any] = {}

    def reserve(ledger: FileCostLedger) -> None:
        outcomes[threading.current_thread().name] = _reserve_outcome(ledger)

    peer = _Peer(path).__enter__()
    releaser = threading.Timer(1.0, peer.release)
    threads = {
        name: threading.Thread(target=reserve, args=(ledger,), name=name)
        for name, ledger in (("first", first), ("second", second), ("third", third))
    }
    try:
        releaser.start()
        threads["first"].start()
        time.sleep(0.1)
        threads["second"].start()
        # The first wait runs out at 0.5 s; the second tries once until 0.8 s.
        time.sleep(0.5)
        threads["third"].start()
        for thread in threads.values():
            thread.join(_BOUND_S)
    finally:
        releaser.cancel()
        releaser.join()
        peer.release()

    assert waits == [True, False, False, True]
    assert "within 0.50s" in str(outcomes["first"])
    assert "while this call was queued" in str(outcomes["second"])
    # Queued after the wait ran out: it waits, and takes the lock at 1.0 s.
    assert outcomes["third"] == pytest.approx(0.11)
    assert _total(path) == pytest.approx(0.11)


@pytest.mark.serial
def test_a_crash_between_the_folding_write_and_the_removal_never_folds_an_undo_twice(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, recovery = FileCostLedger(path), FileCostLedger(path)
    asyncio.run(_bounded(first.apply({_DAY: 6.0})))
    ledger_module._write_side_file(path, {_DAY: -4.0})
    with monkeypatch.context() as patch:
        # The process stops after its folding write lands, before any removal.
        patch.setattr(ledger_module, "_remove_folded_side_files", lambda *a: None)
        _transact(first)
    assert _document(path)[_DAY] == pytest.approx(2.0)
    assert len(_side_names(path)) == 1
    _transact(recovery)
    assert _document(path)[_DAY] == pytest.approx(2.0)
    assert _side_names(path) == []


@pytest.mark.serial
def test_a_deferral_written_during_a_fold_survives_and_is_folded_once(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_bounded(ledger.apply({_DAY: 1.0})))
    ledger_module._write_side_file(path, {_DAY: 2.0})
    real_read = ledger_module._read_side_file
    written: list[bool] = []

    def read_then_defer(name: str, directory: Path, dir_fd: int) -> dict[str, float]:
        deltas = real_read(name, directory, dir_fd)
        if not written:
            written.append(True)
            ledger_module._write_side_file(path, {_DAY: 3.0})
        return deltas

    with monkeypatch.context() as patch:
        patch.setattr(ledger_module, "_read_side_file", read_then_defer)
        _transact(ledger)
    assert _document(path)[_DAY] == pytest.approx(3.0)
    assert len(_side_names(path)) == 1
    _transact(ledger)
    _transact(ledger)
    assert _document(path)[_DAY] == pytest.approx(6.0)
    assert _side_names(path) == []


@pytest.mark.serial
def test_a_delta_deferred_on_one_day_lands_on_that_day_when_folded_on_the_next(
    ledger: FileCostLedger, path: Path
) -> None:
    asyncio.run(_bounded(ledger.apply({_DAY: 1.0})))
    ledger_module._write_side_file(path, {_DAY: 0.5})
    asyncio.run(_bounded(ledger.apply({_NEXT_DAY: 2.0})))
    document = _document(path)
    assert document[_DAY] == pytest.approx(1.5)
    assert document[_NEXT_DAY] == pytest.approx(2.0)


@pytest.mark.serial
def test_an_unlocked_read_during_a_fold_counts_each_delta_once(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = FileCostLedger(path)
    asyncio.run(_bounded(ledger.apply({_DAY: 1.0})))
    ledger_module._write_side_file(path, {_DAY: 3.0})
    real_files = ledger_module._read_side_files
    folded: list[bool] = []

    def fold_first(target: Path) -> dict[str, dict[str, float]]:
        if not folded:
            folded.append(True)
            _transact(other)
        return real_files(target)

    monkeypatch.setattr(ledger_module, "_read_side_files", fold_first)
    assert asyncio.run(_bounded(ledger.spent(_DAY))) == pytest.approx(4.0)
    assert folded == [True]


@pytest.mark.serial
def test_the_record_is_pruned_only_after_an_in_lock_side_directory_fsync(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for _ in range(65):
        ledger_module._write_side_file(path, {_DAY: 0.01})
    real_sync = ledger_module._fsync_directory_confirmed
    in_lock: list[bool] = []

    def probing_sync(directory: Path) -> bool:
        if Path(directory) == _side_directory(path):
            in_lock.append(not _lock_is_free(path))
        return real_sync(directory)

    monkeypatch.setattr(ledger_module, "_fsync_directory_confirmed", probing_sync)
    _transact(ledger)
    assert len(_document(path)["folded"]) == 65
    assert _side_names(path) == []
    _transact(ledger)
    assert "folded" not in _document(path)
    assert _total(path) == pytest.approx(0.65)
    assert True in in_lock


@pytest.mark.serial
def test_a_read_straddling_a_fold_and_a_prune_retries_and_is_exact(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The read sees an undo file, which is then folded, removed and pruned."""
    other = FileCostLedger(path)
    side = _side_directory(path)
    side.mkdir()
    fakes = [f"{n:032x}" for n in range(64)]
    for fake in fakes:
        (side / f"{fake}.json").write_text("{}", encoding="utf-8")
    path.write_text(
        json.dumps({_DAY: 10.0, "folded": fakes, "seq": 1}), encoding="utf-8"
    )
    ledger_module._write_side_file(path, {_DAY: -4.0})
    real_files = ledger_module._read_side_files
    calls: list[bool] = []

    def fold_and_prune_after_the_first_listing(target: Path) -> dict[str, Any]:
        seen = real_files(target)
        if not calls:
            calls.append(True)
            _transact(other)
            _transact(other)
        return seen

    monkeypatch.setattr(
        ledger_module, "_read_side_files", fold_and_prune_after_the_first_listing
    )
    spent = asyncio.run(_bounded(other.spent(_DAY)))
    assert "folded" not in _document(path)
    assert spent == pytest.approx(6.0)


@pytest.mark.serial
def test_after_release_the_ledger_directory_syncs_then_files_go_then_their_directory(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_bounded(ledger.apply({_DAY: 1.0})))
    ledger_module._write_side_file(path, {_DAY: 0.5})
    (name,) = _side_names(path)
    calls: list[tuple[str, str, bool]] = []
    real_sync = ledger_module._fsync_directory_confirmed
    real_unlink = os.unlink

    def recording_sync(directory: Path) -> bool:
        calls.append(("fsync", Path(directory).name, _lock_is_free(path)))
        return real_sync(directory)

    def recording_unlink(target: Any, *, dir_fd: Any = None) -> None:
        calls.append(("unlink", str(target), _lock_is_free(path)))
        real_unlink(target, dir_fd=dir_fd)

    monkeypatch.setattr(ledger_module, "_fsync_directory_confirmed", recording_sync)
    monkeypatch.setattr(ledger_module.os, "unlink", recording_unlink)
    _transact(ledger)
    assert calls == [
        ("fsync", path.parent.name, True),
        ("unlink", name, True),
        ("fsync", _side_directory(path).name, True),
    ]


@pytest.mark.serial
def test_an_unconfirmed_ledger_directory_sync_removes_nothing_and_nothing_folds_twice(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_bounded(ledger.apply({_DAY: 1.0})))
    ledger_module._write_side_file(path, {_DAY: 0.5})
    real_sync = ledger_module._fsync_directory_confirmed
    with monkeypatch.context() as patch:
        patch.setattr(
            ledger_module,
            "_fsync_directory_confirmed",
            lambda directory: (
                False if Path(directory) == path.parent else real_sync(directory)
            ),
        )
        _transact(ledger)
    assert len(_side_names(path)) == 1
    assert _document(path)[_DAY] == pytest.approx(1.5)
    _transact(ledger)
    assert _side_names(path) == []
    assert _document(path)[_DAY] == pytest.approx(1.5)


@pytest.mark.serial
def test_an_unconfirmed_in_lock_side_directory_sync_skips_the_prune(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _side_directory(path).mkdir()
    gone = [f"{n:032x}" for n in range(70)]
    path.write_text(json.dumps({_DAY: 1.0, "folded": gone, "seq": 1}), encoding="utf-8")
    ledger_module._write_side_file(path, {_DAY: 0.5})
    real_sync = ledger_module._fsync_directory_confirmed
    with monkeypatch.context() as patch:
        patch.setattr(
            ledger_module,
            "_fsync_directory_confirmed",
            lambda d: False if Path(d) == _side_directory(path) else real_sync(d),
        )
        _transact(ledger)
    assert set(gone) <= set(_document(path)["folded"])
    _transact(ledger)
    assert "folded" not in _document(path)
    assert _document(path)[_DAY] == pytest.approx(1.5)


@pytest.mark.serial
def test_a_listed_side_file_removed_before_the_unlocked_reader_opens_it_is_skipped(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = FileCostLedger(path)
    asyncio.run(_bounded(other.apply({_DAY: 1.0})))
    ledger_module._write_side_file(path, {_DAY: 2.0})
    real_read = ledger_module._read_side_file
    folded: list[bool] = []

    def fold_and_remove_first(name: str, directory: Path, dir_fd: int) -> Any:
        if not folded:
            folded.append(True)
            _transact(other)
        return real_read(name, directory, dir_fd)

    monkeypatch.setattr(ledger_module, "_read_side_file", fold_and_remove_first)
    assert asyncio.run(_bounded(ledger.spent(_DAY))) == pytest.approx(3.0)
    assert folded == [True]


@pytest.mark.serial
def test_a_recorded_side_file_another_transaction_removed_is_skipped_at_removal(
    ledger: FileCostLedger, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_bounded(ledger.apply({_DAY: 1.0})))
    ledger_module._write_side_file(path, {_DAY: 0.5})
    with monkeypatch.context() as patch:
        patch.setattr(ledger_module, "_remove_folded_side_files", lambda *a: None)
        _transact(ledger)
    (name,) = _side_names(path)
    real_fold = ledger_module._fold_side_files

    def another_transaction_removes_it(data: dict, target: Path) -> list[str]:
        names = real_fold(data, target)
        (_side_directory(path) / name).unlink()
        return names

    monkeypatch.setattr(
        ledger_module, "_fold_side_files", another_transaction_removes_it
    )
    _transact(ledger)
    assert _side_names(path) == []
    assert _document(path)[_DAY] == pytest.approx(1.5)


def _a_commit_lands_each_read(monkeypatch: Any) -> None:
    """Every listing of the side files is crossed by a write of the document."""
    real_files = ledger_module._read_side_files

    def a_commit_lands_each_time(target: Path) -> dict[str, Any]:
        seen = real_files(target)
        document = _document(target)
        document["seq"] += 1
        target.write_text(json.dumps(document), encoding="utf-8")
        return seen

    monkeypatch.setattr(ledger_module, "_read_side_files", a_commit_lands_each_time)


@pytest.mark.serial
def test_the_upper_bound_fallback_warns_once_per_ledger_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Under a writer storm every crossed read falls back; only the first one per ledger warns."""
    paths = [tmp_path / "a.json", tmp_path / "b.json"]
    for path in paths:
        path.write_text(json.dumps({_DAY: 5.0, "seq": 1}), encoding="utf-8")
    _a_commit_lands_each_read(monkeypatch)
    with caplog.at_level(logging.DEBUG, logger=ledger_module.__name__):
        for path in (*paths, *paths, *paths):
            assert asyncio.run(
                _bounded(FileCostLedger(path).spent(_DAY))
            ) == pytest.approx(5.0)
    fallbacks = [r for r in caplog.records if "upper bound" in r.getMessage()]
    assert len(fallbacks) == 6
    warned = [r for r in fallbacks if r.levelno == logging.WARNING]
    assert sorted(r.getMessage().split()[3] for r in warned) == sorted(
        str(path) for path in paths
    )
    assert all(r.levelno == logging.DEBUG for r in fallbacks if r not in warned)


@pytest.mark.serial
def test_the_upper_bound_fallback_warns_again_after_an_exact_read(
    ledger: FileCostLedger,
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A storm warns once; an exact read ends it, so the next storm warns again."""
    path.write_text(json.dumps({_DAY: 5.0, "seq": 1}), encoding="utf-8")

    def storm() -> None:
        with monkeypatch.context() as patch:
            _a_commit_lands_each_read(patch)
            for _ in range(3):
                asyncio.run(_bounded(ledger.spent(_DAY)))

    with caplog.at_level(logging.DEBUG, logger=ledger_module.__name__):
        storm()
        storm()
        assert asyncio.run(_bounded(ledger.spent(_DAY))) == 5.0
        storm()
    fallbacks = [r for r in caplog.records if "upper bound" in r.getMessage()]
    assert len(fallbacks) == 9
    assert [r.levelno for r in fallbacks].count(logging.WARNING) == 2
    assert fallbacks[0].levelno == logging.WARNING
    assert fallbacks[6].levelno == logging.WARNING


@pytest.mark.serial
def test_an_exact_read_ends_the_storm_of_its_own_ledger_path_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An exact read of one ledger leaves another ledger's storm warned once."""
    paths = [tmp_path / "a.json", tmp_path / "b.json"]
    for path in paths:
        path.write_text(json.dumps({_DAY: 5.0, "seq": 1}), encoding="utf-8")

    def storm() -> None:
        with monkeypatch.context() as patch:
            _a_commit_lands_each_read(patch)
            for path in paths:
                asyncio.run(_bounded(FileCostLedger(path).spent(_DAY)))

    with caplog.at_level(logging.DEBUG, logger=ledger_module.__name__):
        storm()
        assert asyncio.run(_bounded(FileCostLedger(paths[0]).spent(_DAY))) == 5.0
        storm()
    warned = [
        r.getMessage().split()[3]
        for r in caplog.records
        if "upper bound" in r.getMessage() and r.levelno == logging.WARNING
    ]
    assert warned == [str(paths[0]), str(paths[1]), str(paths[0])]


@pytest.mark.asyncio
async def test_a_ledger_resolves_its_path_once_however_many_steps_it_takes(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock_file = str(ledger_module._ledger_lock_path(path))
    resolved: list[object] = []
    real = os.path.realpath

    def counted(given: Any, *args: Any, **kwargs: Any) -> str:
        if str(given) == lock_file:
            resolved.append(given)
        return real(given, *args, **kwargs)

    monkeypatch.setattr(ledger_module.os.path, "realpath", counted)
    ledger = FileCostLedger(path)
    for _ in range(3):
        await _bounded(ledger.reserve("2026-11-01", 1.0, 0.0))
        await _bounded(ledger.apply({"2026-11-01": 1.0}))

    assert len(resolved) == 1


def _end_the_loop_behind_a_peer(
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
    step: Callable[[], Awaitable[Any]],
) -> None:
    """End an asyncio.run with step's write waiting on a flock a peer lets go of after."""
    waiting = reached_the_lock_wait(monkeypatch)
    with _Peer(path) as peer:
        timer = threading.Timer(0.2, peer.release)

        async def main() -> None:
            asyncio.ensure_future(step())
            try:
                assert await asyncio.to_thread(waiting.wait, _BOUND_S)
            finally:
                timer.start()

        asyncio.run(main())
        timer.join(_BOUND_S)


def _budget_on(ledger: FileCostLedger) -> CostBudget:
    return CostBudget(pricing=CostRates(usd_per_prompt_token=1.0), ledger=ledger)


def test_a_settle_at_a_loops_end_is_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    ledger = FileCostLedger(tmp_path / "day.json")
    budget = _budget_on(ledger)

    with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
        _end_the_loop_behind_a_peer(
            tmp_path / "day.json", monkeypatch, lambda: budget.settle_usd(1.0)
        )
        asyncio.run(_bounded(budget.reserve_before_call(0.0)))

    assert asyncio.run(_bounded(ledger.spent(utc_day_key()))) == 1.0
    assert budget.session_spent_usd == 1.0
    assert "marking ledger unusable" not in caplog.text


def test_a_reserve_at_a_loops_end_is_undone_on_the_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = FileCostLedger(tmp_path / "day.json")
    budget = _budget_on(ledger)

    _end_the_loop_behind_a_peer(
        tmp_path / "day.json", monkeypatch, lambda: budget.reserve_before_call(1.0)
    )

    # Read before any later step, so it is the cut-off step that undid its hold.
    assert asyncio.run(_bounded(ledger.spent(utc_day_key()))) == 0.0
    assert budget.reserved_usd == 0.0
    asyncio.run(_bounded(budget.reserve_before_call(0.0)))
    assert asyncio.run(_bounded(ledger.spent(utc_day_key()))) == 0.0


def test_a_release_at_a_loops_end_gives_back_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = FileCostLedger(tmp_path / "day.json")
    budget = _budget_on(ledger)
    day = utc_day_key()
    held = asyncio.run(_bounded(budget.reserve_before_call(1.0)))
    asyncio.run(_bounded(ledger.apply({day: 1.0})))

    _end_the_loop_behind_a_peer(
        tmp_path / "day.json", monkeypatch, lambda: budget.release_reservation(held)
    )
    asyncio.run(_bounded(budget.reserve_before_call(0.0)))

    assert asyncio.run(_bounded(ledger.spent(day))) == 1.0
    assert budget.reserved_usd == 0.0


def test_a_call_cancelled_on_the_lane_gives_its_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, proceed = gated_ledger_write(monkeypatch)
    ledger = FileCostLedger(tmp_path / "day.json")

    async def main() -> Any:
        task = asyncio.ensure_future(ledger.apply({_DAY: 1.0}))
        assert await asyncio.to_thread(entered.wait, _BOUND_S)
        task.cancel()
        for _ in range(5):
            await asyncio.sleep(0)
        assert not task.done()
        proceed.set()
        return await _bounded(task)

    assert asyncio.run(main()) == {_DAY: 1.0}
    assert asyncio.run(_bounded(ledger.spent(_DAY))) == 1.0


@pytest.mark.asyncio
async def test_a_call_cancelled_on_the_lane_gives_its_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    waiting = reached_the_lock_wait(monkeypatch)
    _short_wait(monkeypatch)
    ledger = FileCostLedger(tmp_path / "day.json")

    with _Peer(tmp_path / "day.json"):
        task = asyncio.ensure_future(ledger.reserve(_DAY, 1.0, 0.0))
        assert await asyncio.to_thread(waiting.wait, _BOUND_S)
        task.cancel()
        with pytest.raises(DayLedgerBusyError):
            await _bounded(task)

    assert await _bounded(ledger.spent(_DAY)) == 0.0
