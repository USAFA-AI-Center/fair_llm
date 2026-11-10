# <NOT_REVIEWED>
# fairlib/core/_wait_out.py
"""Wait for a future to end whatever happens to the caller."""

from __future__ import annotations

import asyncio
from typing import Any


async def wait_out(future: "asyncio.Future[Any]") -> bool:
    """Wait for future to end whatever happens to the caller; True when it was cancelled.

    No cancel of the caller reaches future, and what future runs bounds the wait.
    """
    cancelled = False
    while not future.done():
        try:
            await asyncio.wait({future})
        except asyncio.CancelledError:
            cancelled = True
    return cancelled
