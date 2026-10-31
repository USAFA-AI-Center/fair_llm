# <NOT_REVIEWED>
"""Structured run-trace recording built on the FAIR event bus."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from types import TracebackType
from typing import Any, Iterable, Optional
from uuid import uuid4

from pydantic import BaseModel

from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    AddedNullsRemovedEvent,
    AgentStepEvent,
    BoundedRunEvent,
    ChatTemplateFallbackEvent,
    ConstrainedDecodingDeclinedEvent,
    DegradedResponseEvent,
    FairlibEvent,
    LoopGuardTrippedEvent,
    MemorySummarizedEvent,
    ModelInvocationEvent,
    ModelRequestEvent,
    ModelStreamEndEvent,
    ModelStreamStartEvent,
    PlannerParseErrorEvent,
    ResponseRepeatEvent,
    SubscriptionHandle,
    ToolBatchScheduledEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
    ToolCallRetryEvent,
    TruncatedFinalAnswerEvent,
)
from fairlib.core.json_utils import plain_data
from fairlib.core.limits import exact_isinstance, exception_text, exception_type_name
from fairlib.core.message import Message
from fairlib.core.persistence import (
    json_document_text,
    strict_json_data,
    write_text_atomic,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


_TRACE_EVENT_TYPES: tuple[type[FairlibEvent], ...] = (
    AgentStepEvent,
    PlannerParseErrorEvent,
    ToolCallPreEvent,
    ToolCallPostEvent,
    ToolCallRetryEvent,
    ToolBatchScheduledEvent,
    LoopGuardTrippedEvent,
    ResponseRepeatEvent,
    MemorySummarizedEvent,
    # Stream start and end give per-call accounting; the per-token
    # ModelStreamChunkEvent is not traced because it would repeat the
    # model output the committed messages already carry.
    ModelStreamStartEvent,
    ModelStreamEndEvent,
    # One-shot calls get the same per-call accounting; the event carries a
    # request digest and counts, never the request or reply text.
    ModelInvocationEvent,
    # The role order each request reached its provider in, joined to the
    # accounting by request digest; it carries the rendered prompt text only
    # when the adapter was constructed to capture it.
    ModelRequestEvent,
    # A local model that read a plain transcript instead of its chat
    # template, joined to its request by digest; it carries no prompt text.
    ChatTemplateFallbackEvent,
    # One record per bounded child run: the entry point, the tool it was a
    # dispatch of, the level required and the level achieved, the effective
    # bounds and how the run ended, never its arguments or result.
    BoundedRunEvent,
    # A planner call the route could not constrain, with the model's reason,
    # and a final answer returned although the output budget cut it off.
    ConstrainedDecodingDeclinedEvent,
    TruncatedFinalAnswerEvent,
    # The keys an adapter removed from a strict-mode reply because the model
    # wrote null for them, so the reply the model wrote is reproducible.
    AddedNullsRemovedEvent,
    # A model call that failed as a DegradedResponse, with its kind, status
    # and retry_after, so a degraded run is reproducible from its trace.
    DegradedResponseEvent,
)


@dataclass(frozen=True)
class TraceEventRecord:
    """Append-only record of one event observed during a run.

    sequence is the event's position in the run, counting from 0; event_type
    is the event's class name; timestamp is when it was recorded, as ISO 8601
    text; payload holds the event's fields as JSON data.
    """

    sequence: int
    event_type: str
    timestamp: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class TraceStepRecord:
    """Causal view of events grouped by agent step.

    step is the agent step the events belong to; events holds its records in
    sequence order.
    """

    step: int
    events: tuple[TraceEventRecord, ...] = ()


@dataclass(frozen=True)
class AgentRunTrace:
    """Structured trace for one agent run.

    status is how the run ended: "ok" for a run that returned and "error" for
    one that raised. started_at and ended_at are ISO 8601 text. output is the
    run's answer, or None when it failed; error_type and error_message name
    the failure, or are None. metadata is the caller's data stored with the
    trace.

    events is the full append-only record in sequence order. steps groups
    the same records by agent step, and before_first_step holds the records
    that precede the loop's first step (for example a compaction of the
    input before the loop starts), so every record appears in exactly one
    of the two.
    """

    run_id: str
    status: str
    started_at: str
    ended_at: str
    input: str
    output: Optional[str] = None
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    events: tuple[TraceEventRecord, ...] = ()
    steps: tuple[TraceStepRecord, ...] = ()
    before_first_step: tuple[TraceEventRecord, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the trace as plain data, the document save writes."""
        return {
            "run_id": self.run_id,
            "status": self.status,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "input": self.input,
            "output": self.output,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "metadata": plain_data(self.metadata, expand_dataclasses=False),
            "events": [asdict(event) for event in self.events],
            "steps": [
                {
                    "step": step.step,
                    "events": [asdict(event) for event in step.events],
                }
                for step in self.steps
            ],
            "before_first_step": [asdict(event) for event in self.before_first_step],
        }

    async def save(self, path: str | Path) -> Path:
        """Write this trace as strict, stable JSON, atomically, and return the path.

        The document is built and written in a worker thread, so a long trace
        does not hold the event loop. Cancelling the await does not stop a write
        already started; the file is replaced whole or left as it was. Do not
        mutate the trace while a save is pending.

        Raises:
            ConfigurationError: When the metadata is not JSON data, naming
                the key path (see strict_json_data); nothing is written.
        """
        return await asyncio.to_thread(self._write, Path(path))

    def _write(self, target: Path) -> Path:
        text = json_document_text(strict_json_data(self.to_dict(), what="Trace"))
        target.parent.mkdir(parents=True, exist_ok=True)
        return write_text_atomic(target, text)


class TraceRecorder:
    """Subscribe to an event bus and build an append-only run trace.

    The trace records each event as the bus carries it. A ModelRequestEvent
    carries the rendered prompt text only when its adapter was constructed
    with capture_rendered_prompt=True; that adapter flag is the one opt-in
    for prompt text, in the trace as on the bus.
    """

    def __init__(
        self,
        bus: AgentEventBus,
        *,
        run_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.bus = bus
        self.run_id = run_id or uuid4().hex
        self.metadata = dict(metadata or {})
        self.started_at = _utc_now()
        self._records: list[TraceEventRecord] = []
        self._handles: list[SubscriptionHandle] = []
        self._closed = False

    def __enter__(self) -> "TraceRecorder":
        self.start()
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        self.stop()

    def start(self) -> None:
        if self._handles:
            return
        for event_type in _TRACE_EVENT_TYPES:
            self._handles.append(self.bus.subscribe(event_type, self.record))

    def stop(self) -> None:
        if self._closed:
            return
        for handle in list(self._handles):
            self.bus.unsubscribe(handle)
        self._handles.clear()
        self._closed = True

    def record(self, event: FairlibEvent) -> None:
        self._records.append(
            TraceEventRecord(
                sequence=len(self._records),
                event_type=type(event).__name__,
                timestamp=_utc_now(),
                payload=_to_trace_payload(event),
            )
        )

    def finish(
        self,
        *,
        input_text: str,
        output: Optional[str] = None,
        error: Optional[BaseException] = None,
    ) -> AgentRunTrace:
        self.stop()
        status = "error" if error is not None else "ok"
        before_first_step, steps = _group_steps(self._records)
        return AgentRunTrace(
            run_id=self.run_id,
            status=status,
            started_at=self.started_at,
            ended_at=_utc_now(),
            input=input_text,
            output=output,
            error_type=exception_type_name(error) if error is not None else None,
            error_message=exception_text(error) if error is not None else None,
            events=tuple(self._records),
            steps=tuple(steps),
            before_first_step=before_first_step,
            metadata=dict(self.metadata),
        )


def _group_steps(
    records: Iterable[TraceEventRecord],
) -> tuple[tuple[TraceEventRecord, ...], list[TraceStepRecord]]:
    """Group records by agent step; return (before_first_step, steps).

    A record whose payload carries an int step belongs to that step. A
    record without one belongs to the step open at its sequence: the step of
    the latest AgentStepEvent recorded before it, since that event fires as
    the loop starts a step and nothing but the next one ends it, so a record
    after the last AgentStepEvent belongs to the last step. A step-less
    record before any AgentStepEvent belongs to no step and is returned in
    before_first_step. Records keep their sequence order in every group.
    """
    step_event_type = AgentStepEvent.__name__
    before_first_step: list[TraceEventRecord] = []
    by_step: dict[int, list[TraceEventRecord]] = {}
    open_step: Optional[int] = None
    for record in records:
        step = record.payload.get("step")
        if type(step) is int:
            if record.event_type == step_event_type:
                open_step = step
            by_step.setdefault(step, []).append(record)
        elif open_step is not None:
            by_step[open_step].append(record)
        else:
            before_first_step.append(record)
    steps = [
        TraceStepRecord(step=step, events=tuple(events))
        for step, events in sorted(by_step.items())
    ]
    return tuple(before_first_step), steps


def _to_trace_payload(value: Any) -> Any:
    if exact_isinstance(value, BaseException):
        # The exception may come from a plugin, a provider or a tool, so its
        # class, type name and text are read through the helpers that never
        # raise, before any check that would consult its own __class__.
        return {
            "error_type": exception_type_name(value),
            "message": exception_text(value),
        }
    if isinstance(value, Message):
        return value.to_dict()
    if exact_isinstance(value, BaseModel):
        # A model (a tool's typed output, a model tool input) is written as
        # its JSON data, the form its fields validate back from; a model
        # holding a value with no JSON form is written as its repr, like any
        # other value without one.
        try:
            dumped = value.model_dump(mode="json")
        except Exception:
            return repr(value)
        return _to_trace_payload(dumped)
    if is_dataclass(value):
        result: dict[str, Any] = {}
        for item in fields(value):
            result[item.name] = _to_trace_payload(getattr(value, item.name))
        return result
    if isinstance(value, tuple):
        return [_to_trace_payload(item) for item in value]
    if isinstance(value, list):
        return [_to_trace_payload(item) for item in value]
    if isinstance(value, dict):
        # An enum key is written as its value, like an enum value below.
        return {
            str(k.value if isinstance(k, Enum) else k): _to_trace_payload(v)
            for k, v in value.items()
        }
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _to_trace_payload(value.to_dict())
    if isinstance(value, Enum):
        # An enum member is written as its value, the stable wire form.
        return _to_trace_payload(value.value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


__all__ = [
    "AgentRunTrace",
    "TraceEventRecord",
    "TraceRecorder",
    "TraceStepRecord",
]
