# <NOT_REVIEWED>
# tests/core/ledger_gate.py
"""A ledger write held open, so a test can act while a step is running."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

import fairlib.core.file_cost_ledger as ledger_module
import fairlib.core.posix_file_lock as lock_module

HOLD_SECONDS = 10


def gated_ledger_write(
    monkeypatch: pytest.MonkeyPatch, at: int = 1, hold_seconds: float = HOLD_SECONDS
) -> tuple[threading.Event, threading.Event]:
    """Hold ledger write number at until the second event is set; the first marks it reached."""
    entered, proceed = threading.Event(), threading.Event()
    real = ledger_module.write_text_atomic
    writes: list[str] = []

    def gated(path: Any, text: str, **kwargs: Any) -> Path:
        writes.append(text)
        if len(writes) == at:
            entered.set()
            proceed.wait(hold_seconds)
        return real(path, text, **kwargs)

    monkeypatch.setattr(ledger_module, "write_text_atomic", gated)
    return entered, proceed


def reached_the_lock_wait(
    monkeypatch: pytest.MonkeyPatch,
    held_until: Optional[threading.Event] = None,
) -> threading.Event:
    """An event set once a ledger call has found the flock busy and is waiting for it.

    With held_until, the wait goes no further until that event is set, for at most
    HOLD_SECONDS, so a test can act inside the wait however slow the machine is.
    """
    waiting = threading.Event()

    def sleep(seconds: float) -> None:
        waiting.set()
        if held_until is not None:
            held_until.wait(HOLD_SECONDS)
        time.sleep(seconds)

    monkeypatch.setattr(
        lock_module, "time", SimpleNamespace(monotonic=time.monotonic, sleep=sleep)
    )
    return waiting
