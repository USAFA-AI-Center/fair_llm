# <NOT_REVIEWED>
"""A day ledger write held open, so a test can act while a budget's step is running."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

import fairlib.core.budget as budget_module

HOLD_SECONDS = 10


def gated_ledger_write(
    monkeypatch: pytest.MonkeyPatch, at: int = 1
) -> tuple[threading.Event, threading.Event]:
    """Hold ledger write number at until the second event is set; the first marks it reached."""
    entered, proceed = threading.Event(), threading.Event()
    real = budget_module.write_text_atomic
    writes: list[str] = []

    def gated(path: Any, text: str, **kwargs: Any) -> Path:
        writes.append(text)
        if len(writes) == at:
            entered.set()
            proceed.wait(HOLD_SECONDS)
        return real(path, text, **kwargs)

    monkeypatch.setattr(budget_module, "write_text_atomic", gated)
    return entered, proceed
