"""Abstract structured trace contracts."""

from __future__ import annotations

import abc
from pathlib import Path
from typing import Any, Optional

from fairlib.core.events import FairlibEvent


class AbstractTraceEventRecord(abc.ABC):
    """Append-only record of one event observed during a run."""


class AbstractTraceStepRecord(abc.ABC):
    """Causal view of events grouped by agent step."""


class AbstractAgentRunTrace(abc.ABC):
    """Structured trace for one agent run."""

    @abc.abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Return the trace as strict JSON data.

        The result holds only dict, list, str, int, float (finite), bool and
        None, with str keys and valid UTF-8 text; an enum member is written
        as its value. fairlib checks what it writes with
        fairlib.core.persistence.strict_json_data, which refuses anything
        else with ConfigurationError naming the key path.
        """

    @abc.abstractmethod
    def save(self, path: str | Path) -> Path:
        """Write the to_dict data and return the path; refused data writes nothing."""


class AbstractTraceRecorder(abc.ABC):
    """Subscribe to an event bus and build an append-only run trace."""

    @abc.abstractmethod
    def start(self) -> None: ...

    @abc.abstractmethod
    def stop(self) -> None: ...

    @abc.abstractmethod
    def record(self, event: FairlibEvent) -> None: ...

    @abc.abstractmethod
    def finish(
        self,
        *,
        input_text: str,
        output: Optional[str] = None,
        error: Optional[BaseException] = None,
    ) -> AbstractAgentRunTrace: ...

    def __enter__(self) -> "AbstractTraceRecorder":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


__all__ = [
    "AbstractAgentRunTrace",
    "AbstractTraceEventRecord",
    "AbstractTraceRecorder",
    "AbstractTraceStepRecord",
]
