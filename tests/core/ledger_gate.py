# <NOT_REVIEWED>
"""A ledger write held open, so a test can act while a step is running."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

import fairlib.core.file_cost_ledger as ledger_module

HOLD_SECONDS = 10


def gated_ledger_write(
    monkeypatch: pytest.MonkeyPatch, at: int = 1
) -> tuple[threading.Event, threading.Event]:
    """Hold ledger write number at until the second event is set; the first marks it reached."""
    entered, proceed = threading.Event(), threading.Event()
    real = ledger_module.write_text_atomic
    writes: list[str] = []

    def gated(path: Any, text: str, **kwargs: Any) -> Path:
        writes.append(text)
        if len(writes) == at:
            entered.set()
            proceed.wait(HOLD_SECONDS)
        return real(path, text, **kwargs)

    monkeypatch.setattr(ledger_module, "write_text_atomic", gated)
    return entered, proceed


def reached_the_lock_wait(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """An event set once a ledger call has found the flock busy and is waiting for it."""
    waiting = threading.Event()
    real = ledger_module._DayLedgerFileLock._stop_waiting

    def stop_waiting(lock: Any) -> bool:
        waiting.set()
        return real(lock)

    monkeypatch.setattr(ledger_module._DayLedgerFileLock, "_stop_waiting", stop_waiting)
    return waiting
