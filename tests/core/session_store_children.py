# <NOT_REVIEWED>
# tests/core/session_store_children.py
"""The second processes the shipped session store tests start.

Each target is a module-level function so a spawn context can import it. A
child writes its outcome to a file the parent names, since a killed child
cannot report any other way, and every wait a parent makes on a child is
bounded by the parent.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, Callable, Tuple

from fairlib.core.errors import PositionConflict
from fairlib.core.limits import exception_type_name
from fairlib.core.message import Message
from fairlib.core.session_records import Commit

BATCH = 4


def commits(session_id: str, start: int, batch: int) -> Tuple[Commit, ...]:
    """One append's records, each saying which batch it is of."""
    return tuple(
        Commit(
            kind="user",
            content=Message.user(
                f"batch {batch} record {i}", metadata={"batch": batch, "index": i}
            ),
            session_id=session_id,
            position=start + i,
            boundary=i == BATCH - 1,
        )
        for i in range(BATCH)
    )


def race_for_position(
    make: Callable[[], Any],
    session_id: str,
    batch: int,
    barrier: Any,
    outcome: str,
) -> None:
    """Append batch at position 0 once every racer is at the barrier; report how it went."""
    store = make()
    barrier.wait(timeout=20.0)
    try:
        asyncio.run(
            store.append(session_id, commits(session_id, 0, batch), expected_position=0)
        )
    except PositionConflict:
        result = "PositionConflict"
    except BaseException as exc:
        result = exception_type_name(exc)
    else:
        result = "won"
    Path(outcome).write_text(result, encoding="utf-8")


def appeared(path: Path, bound_s: float) -> bool:
    """Whether path came to exist within bound_s."""
    deadline = time.monotonic() + bound_s
    while time.monotonic() < deadline:
        if path.exists():
            return True
        time.sleep(0.01)
    return path.exists()
