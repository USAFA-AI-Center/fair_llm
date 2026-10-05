"""The cross-process lock file is opened without following a symbolic link."""

from __future__ import annotations

from pathlib import Path

import pytest

from fairlib.core.budget import CostBudget, CostRates
from fairlib.core.errors import ConfigurationError
from fairlib.modules.orchestration import FileWorkQueue

pytest.importorskip("fcntl")


def _ledger_user(root: Path) -> tuple[Path, object]:
    ledger = root / "day.json"
    budget = CostBudget(
        day_usd_ceiling=10.0,
        rates=CostRates(usd_per_prompt_token=0.001),
        day_ledger_path=ledger,
    )
    return ledger.with_suffix(".json.lock"), lambda: budget.settle_usd(0.1)


def _queue_user(root: Path) -> tuple[Path, object]:
    queue = FileWorkQueue(root / "q")
    return root / "q" / ".queue.lock", lambda: queue.enqueue({"goal": "x"})


@pytest.mark.parametrize("user", [_ledger_user, _queue_user], ids=["ledger", "queue"])
def test_the_lock_open_refuses_a_planted_symlink(tmp_path: Path, user) -> None:
    lock_path, use = user(tmp_path)
    target = tmp_path / "victim"
    lock_path.unlink(missing_ok=True)
    lock_path.symlink_to(target)
    with pytest.raises(ConfigurationError, match="symbolic link"):
        use()
    assert not target.exists()
    assert lock_path.is_symlink()
