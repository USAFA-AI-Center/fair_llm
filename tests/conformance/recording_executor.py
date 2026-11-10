# <NOT_REVIEWED>
# tests/conformance/recording_executor.py
"""A durable executor that records each activity's outcome and answers a repeat from it."""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from fairlib.core.interfaces.durable_executor import AbstractDurableExecutor

Key = Tuple[str, object, int]


class RecordingExecutor(AbstractDurableExecutor):
    """Keys a model call by its step and attempt and a tool call by its call id and attempt.

    The run id is left out of the key, so a second run answers from the first
    run's record. keys holds every key asked for, in order.
    """

    def __init__(self, record: Optional[Dict[Key, Tuple[bool, Any]]] = None) -> None:
        self.record: Dict[Key, Tuple[bool, Any]] = {} if record is None else record
        self.keys: List[Key] = []

    @property
    def replays(self) -> bool:
        return True

    async def model_call(
        self,
        call: Callable[[], Awaitable[Any]],
        *,
        run_id: str,
        step: int,
        attempt: int,
    ) -> Any:
        return await self._activity(("model", step, attempt), call)

    async def tool_call(
        self,
        call: Callable[[], Awaitable[Any]],
        *,
        run_id: str,
        call_id: str,
        tool_name: str,
        attempt: int,
    ) -> Any:
        return await self._activity(("tool", call_id, attempt), call)

    async def _activity(self, key: Key, call: Callable[[], Awaitable[Any]]) -> Any:
        self.keys.append(key)
        if key not in self.record:
            try:
                self.record[key] = (True, await call())
            except Exception as exc:
                self.record[key] = (False, exc)
        answered, outcome = self.record[key]
        if answered:
            return outcome
        raise outcome
