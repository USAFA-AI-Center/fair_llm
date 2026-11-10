# <NOT_REVIEWED>
# fairlib/core/interfaces/durable_executor.py
"""The durable executor contract: where a run's model calls and tool calls take effect."""

from __future__ import annotations

import abc
from typing import Awaitable, Callable, TypeVar

T = TypeVar("T")


class AbstractDurableExecutor(abc.ABC):
    """Runs each model request and each tool effect of an agent's run as one activity.

    Each member returns what call returned or raises what it raised, and lets
    a cancellation propagate. Whether a call id survives a replay, and what a
    paused run or a session log bound to a store does under an executor that
    replays, is not promised.
    """

    @property
    @abc.abstractmethod
    def replays(self) -> bool:
        """Whether a repeated activity answers from its record instead of calling.

        Implement it as a property that returns an exact bool and reads the
        same on every read. False promises that every invocation awaits call
        once. True promises that an activity, named by the arguments other than
        call, awaits call at most once, and that a repeat returns what call
        returned or raises what it raised.
        """

    @abc.abstractmethod
    async def model_call(
        self, call: Callable[[], Awaitable[T]], *, run_id: str, step: int, attempt: int
    ) -> T:
        """Run one model request of step: await call, or answer from the record.

        attempt counts the requests made for step in the run, from 1.
        """

    @abc.abstractmethod
    async def tool_call(
        self,
        call: Callable[[], Awaitable[T]],
        *,
        run_id: str,
        call_id: str,
        tool_name: str,
        attempt: int,
    ) -> T:
        """Run the effect of one tool call: await call, or answer from the record.

        attempt counts the effects of call_id run in the run, from 1, so a
        retry of the call is a new activity.
        """
