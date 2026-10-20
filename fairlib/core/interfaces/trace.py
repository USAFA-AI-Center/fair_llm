# <NOT_REVIEWED>
"""Abstract structured trace contracts."""

from __future__ import annotations

import abc
from pathlib import Path
from typing import Any, Generic, Optional

from typing_extensions import TypeVar

from fairlib.core.events import FairlibEvent
from fairlib.core.interfaces._read_members import checked_members


class AbstractTraceEventRecord(abc.ABC):
    """Append-only record of one event observed during a run.

    An implementation declares the read members below (a frozen dataclass
    with these fields does); fairlib checks a record it receives with
    checked_read_members.
    """

    sequence: int
    """The event's position in the run, counting from 0."""
    event_type: str
    """The event's class name."""
    timestamp: str
    """When the event was recorded, as ISO 8601 text."""
    payload: dict[str, Any]
    """The event's fields as JSON data."""

    @classmethod
    def checked_read_members(cls, value: object) -> "AbstractTraceEventRecord":
        """Return value, typed as AbstractTraceEventRecord, when it carries every read member.

        value must be an instance of AbstractTraceEventRecord with each declared
        member present and of its declared type, read by real type: an int
        member is exactly an int (a bool is refused), a str member exactly a
        str, a dict member a dict, a tuple member exactly a tuple. Each member
        is read once. Every fairlib seam that receives a trace event record it
        did not build calls this, and so does a store author receiving one.

        Raises:
            ConfigurationError: Naming the class and the member, when a
                member is missing, has another type, or its read raises (a
                FairlibError the read raises propagates).
        """
        return checked_members(AbstractTraceEventRecord, value)


EventT = TypeVar(
    "EventT",
    bound=AbstractTraceEventRecord,
    default=AbstractTraceEventRecord,
    covariant=True,
)


class AbstractTraceStepRecord(abc.ABC, Generic[EventT]):
    """Causal view of events grouped by agent step.

    The type argument is the event record type the step holds; a bare
    AbstractTraceStepRecord holds AbstractTraceEventRecord. An
    implementation declares the read members below and names its event
    record type as the type argument (or declares the abstract one).
    """

    step: int
    """The agent step the events belong to."""
    events: tuple[EventT, ...]
    """The step's event records in sequence order."""

    @classmethod
    def checked_read_members(cls, value: object) -> "AbstractTraceStepRecord":
        """Return value, typed as AbstractTraceStepRecord, when it carries every read member.

        value must be an instance of AbstractTraceStepRecord with each declared
        member present and of its declared type, read by real type: an int
        member is exactly an int (a bool is refused), a str member exactly a
        str, a dict member a dict, a tuple member exactly a tuple whose events
        each pass AbstractTraceEventRecord.checked_read_members. Each member is
        read once. Every fairlib seam that receives a trace step record it did
        not build calls this, and so does a store author receiving one.

        Raises:
            ConfigurationError: Naming the class and the member, when a
                member is missing, has another type, or its read raises (a
                FairlibError the read raises propagates).
        """
        return checked_members(AbstractTraceStepRecord, value)


StepT = TypeVar(
    "StepT",
    bound=AbstractTraceStepRecord,
    default=AbstractTraceStepRecord,
    covariant=True,
)


class AbstractAgentRunTrace(abc.ABC, Generic[EventT, StepT]):
    """Structured trace for one agent run.

    The type arguments are the event and step record types the trace holds;
    a bare AbstractAgentRunTrace holds the abstract records. An
    implementation declares the read members below (a frozen dataclass with
    these fields does) and names its record types as type arguments. A
    member written as a property, or narrowed past the type argument, is a
    type error in the implementation.
    """

    run_id: str
    """The run's id."""
    status: str
    """How the run ended: completed or failed."""
    started_at: str
    """When the run started, as ISO 8601 text."""
    ended_at: str
    """When the run ended, as ISO 8601 text."""
    input: str
    """The run's input text."""
    output: Optional[str]
    """The run's answer, or None when it failed."""
    error_type: Optional[str]
    """The failure's exception type name, or None."""
    error_message: Optional[str]
    """The failure's text, or None."""
    events: tuple[EventT, ...]
    """Every event record of the run in sequence order."""
    steps: tuple[StepT, ...]
    """The same records grouped by agent step."""
    before_first_step: tuple[EventT, ...]
    """The records that precede the loop's first step."""
    metadata: dict[str, Any]
    """The caller's data stored with the trace, strict JSON data."""

    @classmethod
    def checked_read_members(cls, value: object) -> "AbstractAgentRunTrace":
        """Return value, typed as AbstractAgentRunTrace, when it carries every read member.

        value must be an instance of AbstractAgentRunTrace with each declared
        member present and of its declared type, read by real type: an int
        member is exactly an int (a bool is refused), a str member exactly a
        str, a dict member a dict, a tuple member exactly a tuple whose step and
        event records each pass their own checked_read_members. Each member is
        read once. Every fairlib seam that receives a trace it did not build
        calls this, and so does a store author receiving one.

        Raises:
            ConfigurationError: Naming the class and the member, when a
                member is missing, has another type, or its read raises (a
                FairlibError the read raises propagates).
        """
        return checked_members(AbstractAgentRunTrace, value)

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
