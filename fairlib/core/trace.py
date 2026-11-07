# <NOT_REVIEWED>
"""Structured run-trace recording built on the FAIR event bus."""

from __future__ import annotations

import asyncio
import threading
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Optional, Union

from pydantic import BaseModel

from fairlib.core.chat_model import ChatModel, checked_chat_model
from fairlib.core.errors import ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    AddedNullsRemovedEvent,
    AgentRunEndEvent,
    AgentRunStartEvent,
    AgentStepEvent,
    AuthorizationEvent,
    AuthorizerChainChangedEvent,
    BoundedRunEvent,
    ChatTemplateFallbackEvent,
    CompactionFailedEvent,
    ConstrainedDecodingDeclinedEvent,
    ContextContributedEvent,
    DegradedResponseEvent,
    DraftRejectedEvent,
    FairlibEvent,
    LoopGuardTrippedEvent,
    MemorySummarizedEvent,
    ModelInvocationEvent,
    ModelRequestEvent,
    ModelRetryEvent,
    ModelStreamEndEvent,
    ModelStreamStartEvent,
    ObservationWithheldEvent,
    PlannerParseErrorEvent,
    ResponseRepeatEvent,
    SubscriptionHandle,
    ToolBatchScheduledEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
    ToolCallRetryEvent,
    ToolRunStateIgnoredEvent,
    TruncatedFinalAnswerEvent,
)
from fairlib.core.json_utils import plain_data
from fairlib.core.limits import (
    exact_isinstance,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.message import Message
from fairlib.core.persistence import (
    json_document_text,
    read_json_document,
    strict_json_data,
    write_text_atomic,
)
from fairlib.core.session_records import SESSION_RECORD_TYPES, NeedsInput
from fairlib.core.tool_executor import current_run_id

if TYPE_CHECKING:
    from fairlib.core.interfaces.agent import AbstractAgent


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# The recorders whose run the current context is inside, outermost first.
_RECORDING: ContextVar[tuple["TraceRecorder", ...]] = ContextVar(
    "fairlib_trace_recording", default=()
)

_TRACE_EVENT_TYPES: tuple[type[FairlibEvent], ...] = (
    # The run's input and the records its view starts from, each record the
    # session log publishes as it is written, every draft a validator
    # rejected with its feedback, and how the run ended: the view each step
    # read is the fold of the start's records and the records after it.
    AgentRunStartEvent,
    *SESSION_RECORD_TYPES,
    DraftRejectedEvent,
    AgentRunEndEvent,
    AgentStepEvent,
    PlannerParseErrorEvent,
    ToolCallPreEvent,
    ToolCallPostEvent,
    ToolCallRetryEvent,
    ModelRetryEvent,
    ToolBatchScheduledEvent,
    LoopGuardTrippedEvent,
    ResponseRepeatEvent,
    # Each compaction the log records, a trim included, and each it refused.
    MemorySummarizedEvent,
    CompactionFailedEvent,
    # Stream start and end say how each stream ran and ended; the per-token
    # ModelStreamChunkEvent and the ModelStreamAnswerEvent its filter
    # confirms are not traced because they would repeat the model output
    # the committed messages already carry.
    ModelStreamStartEvent,
    ModelStreamEndEvent,
    # Every model call, streamed or not, gets its per-call accounting; the
    # event carries a request digest and counts, never the request or reply
    # text.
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
    # The verdict on each dispatch, who decided it and the arguments it ran
    # with, so a run an authorizer changed is reproducible from its trace.
    AuthorizationEvent,
    # A tool result the input screen withheld from the model, with the
    # screen's reason and never the text, so the withheld result the model
    # read is reproducible from its trace.
    ObservationWithheldEvent,
    # What each context provider added to a model request, which the session
    # log never holds, so each request is reproducible from its trace.
    ContextContributedEvent,
    # A resumed run whose authorizer names changed since its pause, and saved
    # tool state no registered tool took back, so a resumed request that
    # differs from the same run with no pause says why in its trace.
    AuthorizerChainChangedEvent,
    ToolRunStateIgnoredEvent,
)


@dataclass(frozen=True)
class TraceEventRecord:
    """Append-only record of one event observed during a run.

    sequence is the event's position in the run, counting from 0; event_type
    is the event's class name; timestamp is when it was recorded, as ISO 8601
    text; payload holds the event's fields as JSON data, and a session record's
    is the shape its to_dict writes. run_id is the id of the innermost executor
    run the event was delivered in, so a delegated worker's events read as
    its run's, or None for an event delivered outside every run.
    """

    sequence: int
    event_type: str
    timestamp: str
    payload: dict[str, Any]
    run_id: Optional[str]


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

    run_id is the id of the run arun recorded, the one its agent's
    AgentRunStartEvent carried; None for a with block, or for an agent that
    publishes no start. status is how the run ended: "ok" for a run that
    returned its answer, "paused" for one that returned NeedsInput and
    "error" for one that raised. started_at and ended_at are ISO 8601 text.
    output is the run's answer, or None when it paused or failed;
    error_type and error_message name the failure, or are None. metadata is
    the caller's data stored with the trace.

    events is the full append-only record in sequence order. steps groups
    the same records by agent step, and before_first_step holds the records
    that precede the loop's first step (for example a compaction of the
    input before the loop starts), so every record appears in exactly one
    of the two.

    The document to_dict writes and save stores holds format_version and
    the events, not the grouping, which from_dict and load rebuild from
    them.
    """

    run_id: Optional[str]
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
        """Return the trace as plain data, the document save writes and from_dict reads."""
        return {
            "format_version": _TRACE_FORMAT_VERSION,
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
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AgentRunTrace":
        """Read a trace from the document to_dict writes.

        The format version is read first, since a later build may write a
        shape this build cannot read. Each event's payload stays the JSON data
        it was recorded as, and steps and before_first_step are rebuilt from
        the events by the grouping the recorder uses.

        Raises:
            ConfigurationError: When data is not a JSON object or holds a
                value JSON does not have, its format_version is missing, not an
                int from 1 or newer than this build reads, a key is missing or
                unknown, in the document or in an event record, a value has
                the wrong type, or an event's sequence is not its position.
        """
        document = strict_json_data(data, what="A trace document")
        if type(document) is not dict:
            raise ConfigurationError(
                f"A trace document is a JSON object; got {type_name(data)}."
            )
        _check_trace_format_version(document)
        _check_keys(document, _DOCUMENT_KEYS, "A trace document")
        for key in ("status", "started_at", "ended_at", "input"):
            _check_value(document, key, str, "A trace document")
        for key in ("run_id", "output", "error_type", "error_message"):
            _check_value(document, key, (str, type(None)), "A trace document")
        _check_value(document, "metadata", dict, "A trace document")
        _check_value(document, "events", list, "A trace document")
        events = tuple(
            _event_record_from_dict(entry, index)
            for index, entry in enumerate(document["events"])
        )
        before_first_step, steps = _group_steps(events)
        return cls(
            run_id=document["run_id"],
            status=document["status"],
            started_at=document["started_at"],
            ended_at=document["ended_at"],
            input=document["input"],
            output=document["output"],
            error_type=document["error_type"],
            error_message=document["error_message"],
            events=events,
            steps=tuple(steps),
            before_first_step=before_first_step,
            metadata=document["metadata"],
        )

    @classmethod
    async def load(cls, path: str | Path) -> "AgentRunTrace":
        """Read the trace save wrote at path.

        The file is read and its document checked in a worker thread, so a
        long trace does not hold the event loop.

        Raises:
            ConfigurationError: As from_dict does, and naming the file when it
                is not one JSON value or is refused as read_json_document
                refuses a file.
            OSError: When the file cannot be read (FileNotFoundError included).
        """
        return await asyncio.to_thread(cls._read, Path(path))

    @classmethod
    def _read(cls, target: Path) -> "AgentRunTrace":
        return cls.from_dict(read_json_document(target, what="Trace"))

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


# The version of the document AgentRunTrace.to_dict writes, the newest from_dict reads.
_TRACE_FORMAT_VERSION = 1
_DOCUMENT_KEYS = frozenset(
    {
        "format_version",
        "run_id",
        "status",
        "started_at",
        "ended_at",
        "input",
        "output",
        "error_type",
        "error_message",
        "metadata",
        "events",
    }
)
_EVENT_RECORD_KEYS = frozenset(item.name for item in fields(TraceEventRecord))


def _check_trace_format_version(document: dict[str, Any]) -> None:
    if "format_version" not in document:
        raise ConfigurationError(
            "A trace document has no format_version, so this build cannot read "
            "it. Record the run again."
        )
    version = document["format_version"]
    if type(version) is not int or version < 1:
        raise ConfigurationError(
            "A trace document's format_version must be an int from 1."
        )
    if version > _TRACE_FORMAT_VERSION:
        raise ConfigurationError(
            f"A trace document's format_version {version} is newer than this "
            f"build reads ({_TRACE_FORMAT_VERSION}). Read it with the build "
            "that wrote it."
        )


def _check_keys(data: dict[str, Any], keys: frozenset[str], what: str) -> None:
    missing = sorted(keys - data.keys())
    if missing:
        raise ConfigurationError(f"{what} has no {', '.join(missing)}.")
    unknown = sorted(data.keys() - keys)
    if unknown:
        raise ConfigurationError(
            f"{what} holds the unknown key {', '.join(unknown)}, which this "
            "build does not read."
        )


def _check_value(
    data: dict[str, Any],
    key: str,
    kind: Union[type, tuple[type, ...]],
    what: str,
) -> None:
    kinds = kind if isinstance(kind, tuple) else (kind,)
    if type(data[key]) not in kinds:
        names = " or ".join(
            "null" if item is type(None) else item.__name__ for item in kinds
        )
        raise ConfigurationError(
            f"{what}'s {key} must be {names}; got {type_name(data[key])}."
        )


def _event_record_from_dict(entry: Any, index: int) -> TraceEventRecord:
    what = f"A trace document's event {index}"
    if type(entry) is not dict:
        raise ConfigurationError(f"{what} is a JSON object; got {type_name(entry)}.")
    _check_keys(entry, _EVENT_RECORD_KEYS, what)
    _check_value(entry, "sequence", int, what)
    _check_value(entry, "event_type", str, what)
    _check_value(entry, "timestamp", str, what)
    _check_value(entry, "payload", dict, what)
    _check_value(entry, "run_id", (str, type(None)), what)
    if entry["sequence"] != index:
        raise ConfigurationError(
            f"{what} has sequence {entry['sequence']}, not its position {index}."
        )
    return TraceEventRecord(
        sequence=entry["sequence"],
        event_type=entry["event_type"],
        timestamp=entry["timestamp"],
        payload=entry["payload"],
        run_id=entry["run_id"],
    )


def _trace_input_text(user_input: object) -> str:
    """The text of a turn, or the type name of an input that is not one."""
    if exact_isinstance(user_input, Message):
        return user_input.text
    return type_name(user_input)


class TraceRecorder:
    """Subscribe to an event bus and build an append-only run trace.

    A recorder records once and keeps the result on trace, None until then.
    arun records one run of an agent. A with block records every event the bus
    carries while it is open, for a session of several runs or a run fairlib
    starts itself; finish then builds its trace.

    The trace records each event as the bus carries it, stamped with the run
    it was delivered in (current_run_id). arun keeps what is delivered in the
    context it records, a delegated worker's run on the same bus included,
    and what is delivered outside every run, which cannot be attributed. It
    leaves out what another caller's run delivers to the bus, such as the
    calls of a neighbour on a shared model. A with block keeps everything.
    A ModelRequestEvent carries the rendered prompt text only when its adapter
    was constructed with capture_rendered_prompt=True; that adapter flag is
    the one opt-in for prompt text, in the trace as on the bus.

    Raises:
        ConfigurationError: When bus is not an AgentEventBus.
    """

    def __init__(
        self,
        bus: AgentEventBus,
        *,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        if not exact_isinstance(bus, AgentEventBus):
            raise ConfigurationError(
                f"A TraceRecorder records an AgentEventBus; got {type_name(bus)}, "
                "so nothing could be recorded."
            )
        self.bus = bus
        self.metadata = dict(metadata or {})
        self.started_at = _utc_now()
        self.trace: Optional[AgentRunTrace] = None
        self._run_id: Optional[str] = None
        self._input: Optional[str] = None
        self._records: list[TraceEventRecord] = []
        # An event emitted from a thread is recorded under this lock, so its
        # sequence is taken and its record appended as one step.
        self._lock = threading.Lock()
        self._handles: list[SubscriptionHandle] = []
        self._closed = False

    def __enter__(self) -> "TraceRecorder":
        self._refuse_a_second_recording()
        self._subscribe(self._record)
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        self._unsubscribe()

    def _refuse_a_second_recording(self) -> None:
        if self._handles or self._closed:
            raise ConfigurationError(
                "A TraceRecorder records one run or one with block; this one has "
                "been used, so build a new one."
            )

    def _subscribe(self, callback: Callable[[FairlibEvent], None]) -> None:
        self.started_at = _utc_now()
        for event_type in _TRACE_EVENT_TYPES:
            self._handles.append(self.bus.subscribe(event_type, callback))

    def _unsubscribe(self) -> None:
        for handle in self._handles:
            self.bus.unsubscribe(handle)
        self._handles.clear()
        self._closed = True

    def _record(self, event: FairlibEvent) -> None:
        payload = _to_trace_payload(event)
        run_id = current_run_id()
        with self._lock:
            self._records.append(
                TraceEventRecord(
                    sequence=len(self._records),
                    event_type=type(event).__name__,
                    timestamp=_utc_now(),
                    payload=payload,
                    run_id=run_id,
                )
            )

    def _record_own_run(self, event: FairlibEvent) -> None:
        # Most events name no run, so the context they are delivered in does.
        # One delivered in the context this recorder records belongs to its
        # run, a nested worker's run included. One delivered inside another
        # recorder's run, or inside a run no recorder records (a neighbour's
        # call on a shared model), belongs elsewhere. One delivered with no
        # recording context and no run cannot be attributed and is kept,
        # whichever run it came from: a body run_in_executor started, this
        # run's or a neighbour's, reads no run.
        recording = _RECORDING.get()
        if self in recording:
            if self._run_id is None and exact_isinstance(event, AgentRunStartEvent):
                self._run_id = event.run_id
                self._input = _trace_input_text(event.input)
            self._record(event)
        elif not recording and current_run_id() is None:
            self._record(event)

    def finish(
        self,
        *,
        input_text: str,
        output: Union[str, NeedsInput, None] = None,
        error: Optional[BaseException] = None,
    ) -> AgentRunTrace:
        """Stop recording, keep the trace on self.trace and return it."""
        self._unsubscribe()
        paused = exact_isinstance(output, NeedsInput)
        status = "error" if error is not None else "paused" if paused else "ok"
        before_first_step, steps = _group_steps(self._records)
        self.trace = AgentRunTrace(
            run_id=self._run_id,
            status=status,
            started_at=self.started_at,
            ended_at=_utc_now(),
            input=input_text,
            output=output if exact_isinstance(output, str) else None,
            error_type=exception_type_name(error) if error is not None else None,
            error_message=exception_text(error) if error is not None else None,
            events=tuple(self._records),
            steps=tuple(steps),
            before_first_step=before_first_step,
            metadata=dict(self.metadata),
        )
        return self.trace

    async def arun(
        self,
        agent: AbstractAgent,
        user_input: object,
        *,
        metadata: Optional[Mapping[str, Any]] = None,
        **arun_kwargs: Any,
    ) -> Union[str, NeedsInput]:
        """Run agent once, record the run and return its answer or its NeedsInput.

        self.trace holds the run's trace on every path once the run has started,
        and a failure, the run's cancellation included (a caller's deadline), is
        re-raised as it was. Concurrent runs of one agent each take a recorder of
        their own, and each trace holds its own run's events. The agent's model,
        when it declares one, delivers its events to the bus for the run. Binding
        counts, so an agent that binds the same bus around its own run leaves it
        bound here. metadata is added to what the recorder was built with, and
        any other keyword goes to the agent's arun. The recorder judges no input:
        what the agent refuses is that run's failure, held in self.trace. The
        trace's input is the text of the turn the run started with, so a
        Perception's redaction holds there too; before a run starts it is the
        text of a Message input, or the input's type name for any other.

        Raises:
            ConfigurationError: Before arun runs, when the agent's events is not
                this recorder's bus, its llm is not a ChatModel, or the
                recorder has been used. When arun returns anything but text or
                NeedsInput, recorded as the run's failure.
        """
        if agent.events is not self.bus:
            raise ConfigurationError(
                f"{type_name(agent)}.events is not this recorder's AgentEventBus, "
                "so the run's events would not be recorded."
            )
        input_text = _trace_input_text(user_input)
        llm = agent.llm
        if llm is not None:
            checked_chat_model(llm, f"{type_name(agent)}.llm")
        self._refuse_a_second_recording()
        self.metadata.update(metadata or {})
        bound: Optional[ChatModel] = None
        recording = _RECORDING.set((*_RECORDING.get(), self))
        try:
            self._subscribe(self._record_own_run)
            if llm is not None:
                llm.bind_event_bus(self.bus)
                bound = llm
            output = await agent.arun(user_input, **arun_kwargs)
            if not exact_isinstance(output, (str, NeedsInput)):
                raise ConfigurationError(
                    f"{type_name(agent)}.arun returned {type_name(output)} in a traced "
                    "run, which ends in an answer, a pause or a failure."
                )
        except BaseException as exc:
            self.finish(input_text=self._input or input_text, error=exc)
            raise
        else:
            self.finish(input_text=self._input or input_text, output=output)
            return output
        finally:
            if bound is not None:
                bound.unbind_event_bus(self.bus)
            _RECORDING.reset(recording)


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
    if hasattr(value, "to_dict") and callable(value.to_dict):
        # A value that writes its own stored shape, such as a session record,
        # is written as that shape, so it reads back through its reader.
        return _to_trace_payload(value.to_dict())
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
