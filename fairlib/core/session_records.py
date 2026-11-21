# fairlib/core/session_records.py
"""The durable records of a session log, and the values a pause carries.

A session's log is the state of its run. SessionLog appends these records, and
the view a model reads is a pure fold over them. Commit and Range change the
view, Rewound and Reset move it, and Status, Pending and Answered are read by
the fold without entering the view.

A record is also an event: the log publishes each one on the bus an agent binds
to it, so whatever subscribes to the bus holds what the log holds. Dispatch is
by exact type, so each record subclasses FairlibEvent directly.

to_dict writes the shape a store holds, and record_from_dict reads it back. A
RunState is JSON by construction but for its generation_options, which a Pending
checks when it is built. A Commit holds what its kind is, never a rendering of
it: a step is the ToolCallBatch or FinalAnswer the planner returned and an
observation the Observation of one call, which the reader's planner renders, and
a user turn or a correction its literal Message.
"""

import hashlib
import json
import uuid
from dataclasses import dataclass, field, fields, replace
from types import MappingProxyType
from typing import (
    Any,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
    TypeVar,
    Union,
    cast,
    get_args,
)

from fairlib.core.errors import ConfigurationError, InvalidAgentInputError
from fairlib.core.events import FairlibEvent
from fairlib.core.limits import (
    bounded,
    exact_int,
    exact_isinstance,
    exception_text,
    optional_float,
    type_name,
)
from fairlib.core.message import (
    FinalAnswer,
    Message,
    Observation,
    ToolCallBatch,
)
from fairlib.core.persistence import (
    plain_containers,
    read_only_containers,
    strict_json_data,
)
from fairlib.core.sandbox import JsonValue
from fairlib.core.types import SessionStatus, Taint

# The newest record shape this build reads. A record above it is refused, so a
# log a later build wrote is never read as something it is not.
SESSION_LOG_FORMAT_VERSION = 1

CommitKind = Literal["user", "step", "observation", "correction"]

# What a Commit holds: a literal Message for a user turn or a correction, a
# planner's step for a step, and one call's result for an observation.
CommitContent = Union[Message, ToolCallBatch, FinalAnswer, Observation]
RangeCause = Literal["trim", "compaction", "snip"]
RequestOrigin = Literal["tool", "authorizer"]

_RUN_STATE_COUNTS = (
    "step",
    "max_retries",
    "parse_failures",
    "tool_attempts",
    "tool_successes",
    "external_count",
)
_RUN_STATE_TEXTS = ("guard", "callables", "authorizers")

_COMMIT_KINDS = frozenset(get_args(CommitKind))
_RANGE_CAUSES = frozenset(get_args(RangeCause))
_REQUEST_ORIGINS = frozenset(get_args(RequestOrigin))

_V = TypeVar("_V")


def _frozen_json(value: object, what: str) -> Any:
    """Return a read-only copy of a JSON value, refusing anything JSON does not have.

    Mappings read as read-only mappings and lists as tuples, so a holder of a
    record cannot change what the log stores. A value already read-only passes.

    Raises:
        ConfigurationError: When value holds anything strict_json_data refuses,
            holds itself, or nests too deep to copy.
    """
    plain = plain_containers(value, what=what)
    strict_json_data(plain, what=what)
    return read_only_containers(plain, what=what)


def _with_frozen_metadata(message: Message, what: str) -> Message:
    """Return message with its metadata read-only JSON through every level.

    A Message holds its metadata behind a read-only mapping whose nested
    values stay as given; a record holds them frozen, so nothing a holder of
    the record does to them reaches the log. A message with no metadata is
    held as it is.

    Raises:
        ConfigurationError: When the metadata holds anything JSON does not.
    """
    if not message.metadata:
        return message
    return replace(message, metadata=_frozen_json(message.metadata, f"{what}.metadata"))


def _message_document(message: Message, what: str) -> Dict[str, Any]:
    """Write a record's message as plain JSON data, its frozen metadata as dicts and lists."""
    return plain_containers(message.to_dict(), what=what)


def _check_text(value: object, what: str) -> None:
    if type(value) is not str:
        raise ConfigurationError(f"{what} must be a str; got {type_name(value)}.")


def _check_id(value: object, what: str) -> None:
    _check_text(value, what)
    if not value:
        raise ConfigurationError(f"{what} must not be empty.")


def _check_position(value: object, what: str) -> None:
    if type(value) is not int or value < 0:
        raise ConfigurationError(f"{what} must be a log position, an int from 0.")


def _check_format_version(value: object, what: str) -> None:
    if type(value) is not int or value < 1:
        raise ConfigurationError(f"{what}: format_version must be an int from 1.")
    if value > SESSION_LOG_FORMAT_VERSION:
        raise ConfigurationError(
            f"{what}: format_version {value} is newer than this build reads "
            f"({SESSION_LOG_FORMAT_VERSION}). Run the build that wrote it."
        )


def _check_taint(value: object, what: str) -> None:
    if not exact_isinstance(value, Taint):
        raise ConfigurationError(f"{what} must be a Taint; got {type_name(value)}.")


def _stored_taint(data: object, what: str) -> Taint:
    """Read a stored taint, which is its member's value."""
    raw = _required(data, "taint", what)
    for member in Taint:
        if type(raw) is str and raw == member.value:
            return member
    raise ConfigurationError(f"{what}: taint names no Taint member.")


def _check_json_object(value: object, what: str) -> None:
    """Check a value _frozen_json has already frozen is an object."""
    if not exact_isinstance(value, MappingProxyType):
        raise ConfigurationError(f"{what} must be a JSON object.")


def _tuple_of(value: object, kind: Type[_V], what: str) -> Tuple[_V, ...]:
    """Return a list or tuple as a tuple, each entry really of kind."""
    if not exact_isinstance(value, (list, tuple)):
        raise ConfigurationError(
            f"{what} must be a list or tuple; got {type_name(value)}."
        )
    entries = tuple(cast(Sequence[_V], value))
    for entry in entries:
        if not exact_isinstance(entry, kind):
            raise ConfigurationError(
                f"{what} holds {type_name(entry)}; expected {kind.__name__}."
            )
    return entries


def _required(data: object, key: str, what: str) -> Any:
    """Read one key of a stored document, refusing one that is absent."""
    if not exact_isinstance(data, Mapping):
        raise ConfigurationError(f"{what} is {type_name(data)}, not an object.")
    if key not in data:
        raise ConfigurationError(f"{what} has no {key}.")
    return data[key]


def _required_list(data: object, key: str, what: str) -> Any:
    value = _required(data, key, what)
    if not exact_isinstance(value, (list, tuple)):
        raise ConfigurationError(f"{what}: {key} is {type_name(value)}, not a list.")
    return value


def _fields_to_dict(value: Any) -> Dict[str, Any]:
    """Write a value whose every field is JSON, field by field."""
    return {
        item.name: plain_containers(
            getattr(value, item.name), what=f"{type_name(value)}.{item.name}"
        )
        for item in fields(value)
    }


def _fields_from_dict(cls: Type[_V], data: object) -> _V:
    """Read a value whose every field is JSON, refusing one missing a field."""
    names = [item.name for item in fields(cast(Any, cls))]
    return cls(**{name: _required(data, name, cls.__name__) for name in names})


def _minted_id() -> str:
    return uuid.uuid4().hex


def _numbers_as_equality_has_them(value: Any) -> Any:
    if exact_isinstance(value, bool):
        return int(value)
    if exact_isinstance(value, float) and value.is_integer():
        return int(value)
    if exact_isinstance(value, dict):
        return {key: _numbers_as_equality_has_them(item) for key, item in value.items()}
    if exact_isinstance(value, list):
        return [_numbers_as_equality_has_them(item) for item in value]
    return value


def guard_digest(tool_name: str, tool_input: JsonValue, observation: str) -> str:
    """Return the digest a run's guard keeps for one call and what came back.

    Numbers read as equality has them, so 1, 1.0 and True give one digest, as
    do 0 and -0.0, and a value read back from JSON digests as it did before it
    was written. Key order plays no part.

    Raises:
        ConfigurationError: When tool_input is not JSON.
    """
    what = "A guard digest's tool input"
    plain = plain_containers(_frozen_json(tool_input, what), what=what)
    body = json.dumps(
        [tool_name, _numbers_as_equality_has_them(plain), observation],
        sort_keys=True,
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _checked_threshold(value: object) -> Optional[float]:
    if value is None:
        return None
    number = optional_float(value)
    if number is None:
        raise ConfigurationError(
            "RunState.similarity_threshold must be a finite number or None; "
            f"got {type_name(value)}."
        )
    return number


def _check_in_step_entry(entry: Mapping[str, object]) -> None:
    what = "An entry of RunState.in_step"
    for name in ("call_id", "digest"):
        if name not in entry:
            raise ConfigurationError(f"{what} has no {name}.")
        _check_id(entry[name], f"The {name} of {what}")
    for name, flag in entry.items():
        if name not in ("call_id", "digest") and type(flag) is not bool:
            raise ConfigurationError(
                f"{what} holds a flag that is {type_name(flag)}, not a bool."
            )


@dataclass(frozen=True)
class RunState:
    """A run's counters, frozen, so each settled tool step and a pause save them and a resume continues them.

    Each field but generation_options is JSON by construction: digests and
    numbers, never a raw input or observation. Each field's type is checked here,
    so a corrupt record is refused where it is read. generation_options holds the
    caller's values, its mappings and lists read-only at every depth, and Pending
    checks they are JSON when it is built. guard holds guard_digest values, and
    in_step holds one entry per settled call of the unfinished step, its call id,
    a digest and its flags. similarity_threshold reads as a float.

    Raises:
        ConfigurationError: When run_id is not a non-empty str, a count is not a
            non-negative int, similarity_threshold is neither a finite number nor
            None, guard, callables or authorizers is not a list of str, retries
            is not an object of counts, tool_state is not an object, an in_step
            entry is not a call id and a digest with bool flags,
            generation_options is not a mapping with str keys or holds itself,
            or a field is not JSON.
    """

    run_id: str
    step: int = 0
    generation_options: Mapping[str, Any] = field(default_factory=dict)
    max_retries: int = 0
    similarity_threshold: Optional[float] = None
    parse_failures: int = 0
    tool_attempts: int = 0
    tool_successes: int = 0
    guard: Tuple[str, ...] = ()
    external_count: int = 0
    retries: Mapping[str, int] = field(default_factory=dict)
    callables: Tuple[str, ...] = ()
    authorizers: Tuple[str, ...] = ()
    tool_state: Mapping[str, JsonValue] = field(default_factory=dict)
    in_step: Tuple[Mapping[str, JsonValue], ...] = ()

    def __post_init__(self) -> None:
        _check_id(self.run_id, "RunState.run_id")
        for item in fields(self):
            if item.name != "generation_options":
                held = _frozen_json(getattr(self, item.name), f"RunState.{item.name}")
                object.__setattr__(self, item.name, held)
        self._check_field_types()
        threshold = _checked_threshold(self.similarity_threshold)
        object.__setattr__(self, "similarity_threshold", threshold)
        what = "RunState.generation_options"
        if not exact_isinstance(self.generation_options, Mapping):
            raise ConfigurationError(
                f"{what} must be a mapping; got {type_name(self.generation_options)}."
            )
        options = dict(self.generation_options)
        for key in options:
            _check_text(key, f"A key of {what}")
        object.__setattr__(
            self,
            "generation_options",
            read_only_containers(plain_containers(options, what=what), what=what),
        )

    def _check_field_types(self) -> None:
        """Check the fields __post_init__ has frozen, each by its declared type."""
        for name in _RUN_STATE_COUNTS:
            exact_int(getattr(self, name), f"RunState.{name}")
        for name in _RUN_STATE_TEXTS:
            for entry in _tuple_of(getattr(self, name), str, f"RunState.{name}"):
                _check_text(entry, f"An entry of RunState.{name}")
        _check_json_object(self.retries, "RunState.retries")
        for count in self.retries.values():
            exact_int(count, "A count in RunState.retries")
        _check_json_object(self.tool_state, "RunState.tool_state")
        in_step = _tuple_of(self.in_step, MappingProxyType, "RunState.in_step")
        for entry in in_step:
            _check_in_step_entry(entry)

    def to_dict(self) -> Dict[str, Any]:
        """Write the shape a store holds; from_dict reads it back."""
        return _fields_to_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RunState":
        """Read what to_dict wrote.

        Raises:
            ConfigurationError: When a field is missing or refused.
        """
        return _fields_from_dict(cls, data)


@dataclass(frozen=True)
class InputRequest:
    """One question a paused run is waiting on.

    origin says who asked: "tool" for a tool's own question and "authorizer" for
    a policy's Ask. request_id is minted when the request is made. tool_name and
    tool_input name the call the request is about.

    Raises:
        ConfigurationError: When a text field is not a str, request_id is empty,
            origin is neither of the two, or tool_input is not JSON.
    """

    prompt: str
    tool_name: str = ""
    tool_input: JsonValue = None
    origin: RequestOrigin = "tool"
    request_id: str = field(default_factory=_minted_id)

    def __post_init__(self) -> None:
        _check_text(self.prompt, "InputRequest.prompt")
        _check_text(self.tool_name, "InputRequest.tool_name")
        _check_id(self.request_id, "InputRequest.request_id")
        if self.origin not in _REQUEST_ORIGINS:
            raise ConfigurationError(
                f"InputRequest.origin must be one of {sorted(_REQUEST_ORIGINS)}."
            )
        held = _frozen_json(self.tool_input, "InputRequest.tool_input")
        object.__setattr__(self, "tool_input", held)

    def to_dict(self) -> Dict[str, Any]:
        """Write the shape a store holds; from_dict reads it back."""
        return _fields_to_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InputRequest":
        """Read what to_dict wrote.

        Raises:
            ConfigurationError: When a field is missing or refused.
        """
        return _fields_from_dict(cls, data)


@dataclass(frozen=True)
class InputResponse:
    """One answer to an InputRequest, named by its request_id.

    allowed has no default, so a person's approval is never assumed, and it must
    be a real bool. arguments is a rewrite of the call's input, and answer is
    what a tool asked for.

    Raises:
        ConfigurationError: When request_id is not a non-empty str, allowed is
            not a bool, arguments is neither a mapping nor None, or arguments or
            answer is not JSON.
    """

    request_id: str
    allowed: bool
    arguments: Optional[Mapping[str, JsonValue]] = None
    answer: JsonValue = None

    def __post_init__(self) -> None:
        _check_id(self.request_id, "InputResponse.request_id")
        if type(self.allowed) is not bool:
            raise ConfigurationError(
                f"InputResponse.allowed must be a bool; got {type_name(self.allowed)}."
            )
        if self.arguments is not None and not exact_isinstance(self.arguments, Mapping):
            raise ConfigurationError(
                "InputResponse.arguments must be a mapping or None; got "
                f"{type_name(self.arguments)}."
            )
        for name in ("arguments", "answer"):
            held = _frozen_json(getattr(self, name), f"InputResponse.{name}")
            object.__setattr__(self, name, held)

    def to_dict(self) -> Dict[str, Any]:
        """Write the shape a store holds; from_dict reads it back."""
        return _fields_to_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InputResponse":
        """Read what to_dict wrote.

        Raises:
            ConfigurationError: When a field is missing or refused.
        """
        return _fields_from_dict(cls, data)


@dataclass(frozen=True)
class NeedsInput:
    """A run stopped to wait: what arun returns in place of an answer.

    Raises:
        ConfigurationError: When requests is empty or holds anything else. A
            caller answers each request, so an empty one could never end.
    """

    requests: Tuple[InputRequest, ...]

    def __post_init__(self) -> None:
        requests = _tuple_of(self.requests, InputRequest, "NeedsInput.requests")
        if not requests:
            raise ConfigurationError("NeedsInput has nothing to ask.")
        object.__setattr__(self, "requests", requests)


@dataclass(frozen=True)
class ResumeInput:
    """The answers a later arun takes to continue a paused run.

    Raises:
        ConfigurationError: When responses holds anything but InputResponse.
        InvalidAgentInputError: When responses is empty: session_log.pending is
            the read for what waits.
    """

    responses: Tuple[InputResponse, ...]

    def __post_init__(self) -> None:
        responses = _tuple_of(self.responses, InputResponse, "ResumeInput.responses")
        if not responses:
            raise InvalidAgentInputError(
                "ResumeInput holds no answers. Read session_log.pending for what waits."
            )
        object.__setattr__(self, "responses", responses)


@dataclass(frozen=True)
class PendingCall:
    """What a Pending says about one unsettled call of the paused step.

    decision is the decision recorded for the call, requests what it asks with
    their origin, and state the tool's own state. A call with no requests is one
    the batch had not dispatched when it paused.

    Raises:
        ConfigurationError: When call_id is not a non-empty str, requests holds
            anything but InputRequest, or decision or state is not JSON.
    """

    call_id: str
    decision: JsonValue = None
    requests: Tuple[InputRequest, ...] = ()
    state: JsonValue = None

    def __post_init__(self) -> None:
        _check_id(self.call_id, "PendingCall.call_id")
        requests = _tuple_of(self.requests, InputRequest, "PendingCall.requests")
        object.__setattr__(self, "requests", requests)
        for name in ("decision", "state"):
            held = _frozen_json(getattr(self, name), f"PendingCall.{name}")
            object.__setattr__(self, name, held)

    def to_dict(self) -> Dict[str, Any]:
        """Write the shape a store holds; from_dict reads it back."""
        return {
            "call_id": self.call_id,
            "decision": plain_containers(self.decision, what="PendingCall.decision"),
            "requests": [request.to_dict() for request in self.requests],
            "state": plain_containers(self.state, what="PendingCall.state"),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PendingCall":
        """Read what to_dict wrote.

        Raises:
            ConfigurationError: When a field is missing or refused.
        """
        what = "PendingCall"
        return cls(
            call_id=_required(data, "call_id", what),
            decision=_required(data, "decision", what),
            requests=tuple(
                InputRequest.from_dict(entry)
                for entry in _required_list(data, "requests", what)
            ),
            state=_required(data, "state", what),
        )


@dataclass(frozen=True)
class Unavailable:
    """What an InputChannel returns when nobody can answer a request now.

    It is the normal no-answer, never a failure: the call pauses at the top
    level, and inside a delegation it is a Deny saying nobody could be asked.
    """


@dataclass(frozen=True)
class CallResume:
    """What the records say about one unsettled call when a pass resumes it.

    ToolExecutor.run(resume=) takes one per call id. decision is the decision
    recorded for the call, and policy the answers to its Asks. A call whose
    tool paused itself has tool_paused True, and its tool is called again with
    responses, every answer to its own requests so far, and the state it
    raised InputRequired with.

    Raises:
        ConfigurationError: When policy or responses holds anything but
            InputResponse, decision or state is not JSON, tool_paused is not a
            bool, or responses or state is given for a tool that did not pause.
    """

    decision: JsonValue = None
    policy: Tuple[InputResponse, ...] = ()
    responses: Tuple[InputResponse, ...] = ()
    state: JsonValue = None
    tool_paused: bool = False

    def __post_init__(self) -> None:
        for name in ("policy", "responses"):
            answers = _tuple_of(
                getattr(self, name), InputResponse, f"CallResume.{name}"
            )
            object.__setattr__(self, name, answers)
        for name in ("decision", "state"):
            held = _frozen_json(getattr(self, name), f"CallResume.{name}")
            object.__setattr__(self, name, held)
        if type(self.tool_paused) is not bool:
            raise ConfigurationError(
                "CallResume.tool_paused must be a bool; got "
                f"{type_name(self.tool_paused)}."
            )
        if not self.tool_paused and (self.responses or self.state is not None):
            raise ConfigurationError(
                "CallResume.responses and state go back to a tool that paused "
                "itself; tool_paused is False."
            )


@dataclass(frozen=True)
class CallPause:
    """What a paused ToolCallResult holds: why its call waits, and what it waits on.

    requests are the questions the call waits on, with their origin. state is
    what the tool raised InputRequired with, and decision the decision recorded
    for the call. answered holds each channel answer given on a call still
    paused, beside the request it answers.

    Raises:
        ConfigurationError: When requests is empty or holds anything but
            InputRequest, state or decision is not JSON, or an answered entry
            is not a pair of an InputRequest and the InputResponse naming it.
    """

    requests: Tuple[InputRequest, ...]
    state: JsonValue = None
    decision: JsonValue = None
    answered: Tuple[Tuple[InputRequest, InputResponse], ...] = ()

    def __post_init__(self) -> None:
        requests = _tuple_of(self.requests, InputRequest, "CallPause.requests")
        if not requests:
            raise ConfigurationError("CallPause has nothing to ask.")
        object.__setattr__(self, "requests", requests)
        for name in ("state", "decision"):
            held = _frozen_json(getattr(self, name), f"CallPause.{name}")
            object.__setattr__(self, name, held)
        pairs = _tuple_of(self.answered, tuple, "CallPause.answered")
        for pair in pairs:
            if not (
                len(pair) == 2
                and exact_isinstance(pair[0], InputRequest)
                and exact_isinstance(pair[1], InputResponse)
                and pair[1].request_id == pair[0].request_id
            ):
                raise ConfigurationError(
                    "CallPause.answered holds pairs of an InputRequest and the "
                    "InputResponse naming its request_id."
                )
        object.__setattr__(self, "answered", pairs)


@dataclass(frozen=True)
class _RecordStamp:
    """The fields every record carries, which SessionLog.append stamps.

    position is the record's place in the log, -1 until a log writes it, and a
    log's records keep it for good. boundary marks the last record of an append,
    the only places rewind may return to. This is a plain base, not an event, so
    each record stays a direct subclass of FairlibEvent.
    """

    session_id: str = field(default="", kw_only=True)
    position: int = field(default=-1, kw_only=True)
    format_version: int = field(default=SESSION_LOG_FORMAT_VERSION, kw_only=True)
    boundary: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        what = type(self).__name__
        _check_format_version(self.format_version, what)
        _check_text(self.session_id, f"{what}.session_id")
        if type(self.position) is not int or self.position < -1:
            raise ConfigurationError(f"{what}.position must be an int from -1.")
        if type(self.boundary) is not bool:
            raise ConfigurationError(f"{what}.boundary must be a bool.")

    def to_dict(self) -> Dict[str, Any]:
        """Write the shape a store holds; record_from_dict reads it back."""
        return {
            "type": type(self).__name__,
            "session_id": self.session_id,
            "position": self.position,
            "format_version": self.format_version,
            "boundary": self.boundary,
        }


def _stamp_from(data: object, what: str) -> Dict[str, Any]:
    return {
        name: _required(data, name, what)
        for name in ("session_id", "position", "format_version", "boundary")
    }


def _stored_step(
    step: object, call_ids: Tuple[str, ...]
) -> Union[ToolCallBatch, FinalAnswer]:
    """Return a step as a Commit holds it: its document checked, raw_text gone.

    Each tool_input is held as read-only JSON through every level, and the
    step's call ids are the call_ids the Commit names, in order.
    """
    if not exact_isinstance(step, (ToolCallBatch, FinalAnswer)):
        raise ConfigurationError(
            f"A step Commit holds a ToolCallBatch or a FinalAnswer; got {type_name(step)}."
        )
    step = cast(Union[ToolCallBatch, FinalAnswer], step)
    try:
        step.to_dict()
    except ConfigurationError as exc:
        raise ConfigurationError(
            f"A step Commit cannot hold its step: {exception_text(exc)}"
        ) from exc
    if exact_isinstance(step, FinalAnswer):
        if call_ids:
            raise ConfigurationError(
                "A step Commit holding a FinalAnswer names no call ids."
            )
        return replace(step, raw_text=None)
    batch = cast(ToolCallBatch, step)
    actions = []
    minted: List[str] = []
    for number, action in enumerate(batch.actions):
        if action.call_id is None:
            raise ConfigurationError(
                f"A step Commit's action {number} has no call_id; the agent mints one."
            )
        minted.append(action.call_id)
        what = f"Commit.content.actions[{number}].tool_input"
        actions.append(
            replace(action, tool_input=_frozen_json(action.tool_input, what))
        )
    if tuple(minted) != call_ids:
        raise ConfigurationError(
            f"A step Commit names call ids {bounded(', '.join(call_ids), 200)}, but its "
            f"actions hold {bounded(', '.join(minted), 200)}."
        )
    return replace(batch, actions=tuple(actions), raw_text=None)


def _stored_content(
    kind: str, content: object, call_ids: Tuple[str, ...]
) -> CommitContent:
    """Return content as a Commit of kind holds it, refusing a type the kind does not hold."""
    if kind == "step":
        return _stored_step(content, call_ids)
    if kind == "observation":
        if not exact_isinstance(content, Observation):
            raise ConfigurationError(
                f"An observation Commit holds an Observation; got {type_name(content)}."
            )
        try:
            cast(Observation, content).to_dict()
        except ConfigurationError as exc:
            raise ConfigurationError(
                f"An observation Commit cannot hold its result: {exception_text(exc)}"
            ) from exc
        return cast(Observation, content)
    if not exact_isinstance(content, Message):
        raise ConfigurationError(
            f"A {kind} Commit holds a Message; got {type_name(content)}."
        )
    return _with_frozen_metadata(cast(Message, content), "Commit.content")


def content_document(content: CommitContent) -> Dict[str, Any]:
    """The JSON document a Commit's content is stored as; content_from reads it back."""
    if exact_isinstance(content, Message):
        return _message_document(cast(Message, content), "Commit.content")
    return plain_containers(content.to_dict(), what="Commit.content")


def content_from(kind: object, document: object, what: str) -> CommitContent:
    """Read a Commit's content back as the type its kind holds.

    Raises:
        ConfigurationError: When kind is not a Commit kind, or document is
            not what content_document writes for it, as the reader of its
            type states.
    """
    if kind == "observation":
        return Observation.from_dict(document)
    if kind == "step":
        name = document.get("type") if exact_isinstance(document, Mapping) else None
        if type(name) is str and name == "ToolCallBatch":
            return ToolCallBatch.from_dict(document)
        if type(name) is str and name == "FinalAnswer":
            return FinalAnswer.from_dict(document)
        raise ConfigurationError(
            f"{what}: a step's content names neither ToolCallBatch nor FinalAnswer."
        )
    if kind in ("user", "correction"):
        return Message.from_dict(cast(Dict[str, Any], document))
    raise ConfigurationError(f"Commit.kind must be one of {sorted(_COMMIT_KINDS)}.")


def _named_record(data: Mapping[str, Any], name: str) -> str:
    """Name a stored record by its position and session when they read as such."""
    position = data.get("position")
    session = data.get("session_id")
    if type(position) is int and type(session) is str:
        return f"The stored {name} at position {position} of session {bounded(session, 80)!r}"
    return f"A stored {name}"


@dataclass(frozen=True)
class Commit(_RecordStamp, FairlibEvent):
    """One turn of the conversation, which adds to the view once its step settles.

    kind is "user", "step", "observation" or "correction", and content what
    the turn is, never how a planner renders it. A user turn and a correction
    hold their literal Message, its metadata read-only JSON through every
    level. A step holds the ToolCallBatch or FinalAnswer the planner returned,
    without raw_text, each tool_input read-only JSON, and call_ids names its
    actions' call ids in order (a final answer names none). An observation
    holds the Observation of the one call its call_ids names. taint says how
    far the turn's text can be trusted; a writer that says nothing reads
    UNKNOWN. No holder of the record, a subscriber it was published to
    included, can change what the log stores.

    Raises:
        ConfigurationError: When kind is outside that vocabulary, content is
            not the type its kind holds or holds anything its document cannot
            write, call_ids breaks the rule for its kind, or taint is not a
            Taint.
    """

    kind: CommitKind
    content: CommitContent
    call_ids: Tuple[str, ...] = ()
    taint: Taint = Taint.UNKNOWN

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.kind not in _COMMIT_KINDS:
            raise ConfigurationError(
                f"Commit.kind must be one of {sorted(_COMMIT_KINDS)}."
            )
        call_ids = _tuple_of(self.call_ids, str, "Commit.call_ids")
        for call_id in call_ids:
            _check_id(call_id, "A Commit's call id")
        if len(set(call_ids)) != len(call_ids):
            raise ConfigurationError("Two calls of one Commit share an id.")
        if self.kind == "observation" and len(call_ids) != 1:
            raise ConfigurationError(
                f"An observation Commit names exactly one call id; got {len(call_ids)}."
            )
        if self.kind in ("user", "correction") and call_ids:
            raise ConfigurationError(f"A {self.kind} Commit names no call ids.")
        _check_taint(self.taint, "Commit.taint")
        object.__setattr__(self, "call_ids", call_ids)
        object.__setattr__(
            self, "content", _stored_content(self.kind, self.content, call_ids)
        )

    def to_dict(self) -> Dict[str, Any]:
        """Write the shape a store holds; record_from_dict reads it back."""
        return {
            **super().to_dict(),
            "kind": self.kind,
            "content": content_document(self.content),
            "call_ids": list(self.call_ids),
            "taint": self.taint.value,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Commit":
        """Read what to_dict wrote.

        A document holding message and no content is the shape of an earlier
        build, which this build does not read.

        Raises:
            ConfigurationError: When a field is missing or refused, or the
                document is of that earlier shape.
        """
        what = cls.__name__
        kind = _required(data, "kind", what)
        if "content" not in data and "message" in data:
            raise ConfigurationError(
                f"{_named_record(data, what)} holds message and no content, the "
                "shape of an earlier build, which this build does not read; "
                "start the session again."
            )
        return cls(
            kind=kind,
            content=content_from(kind, _required(data, "content", what), what),
            call_ids=_required(data, "call_ids", what),
            taint=_stored_taint(data, what),
            **_stamp_from(data, what),
        )


@dataclass(frozen=True)
class Range(_RecordStamp, FairlibEvent):
    """A span of the log the view reads as other messages from here on.

    from_position and to_position are log positions, the first covered and the
    first not covered, as SessionLog.position reads them, so a record the view
    skips shifts nothing. messages replace whatever the span held, literally,
    and may be empty. cause is "trim", "compaction" or "snip", and
    compactor_id names the compactor that wrote it, if one did. taint says how
    far its messages can be trusted, no weaker than what the span held; a writer
    that says nothing reads UNKNOWN. Each message's metadata is held as
    read-only JSON through every level, so a holder of the record cannot change
    what the log stores.

    Raises:
        ConfigurationError: When a coordinate is not a log position, they are
            out of order, the span runs past the record's own position, cause
            is outside that vocabulary, messages holds anything but Message or
            a message whose metadata holds anything JSON does not, compactor_id
            is neither a str nor None, or taint is not a Taint.
    """

    from_position: int
    to_position: int
    cause: RangeCause
    messages: Tuple[Message, ...] = ()
    compactor_id: Optional[str] = None
    taint: Taint = Taint.UNKNOWN

    def __post_init__(self) -> None:
        super().__post_init__()
        _check_position(self.from_position, "Range.from_position")
        _check_position(self.to_position, "Range.to_position")
        if self.from_position > self.to_position:
            raise ConfigurationError(
                f"Range runs backwards: {self.from_position} to {self.to_position}."
            )
        if 0 <= self.position < self.to_position:
            raise ConfigurationError(
                f"A Range cannot cover what comes after its own position: "
                f"it reaches {self.to_position} from {self.position}."
            )
        if self.cause not in _RANGE_CAUSES:
            raise ConfigurationError(
                f"Range.cause must be one of {sorted(_RANGE_CAUSES)}."
            )
        if self.compactor_id is not None:
            _check_id(self.compactor_id, "Range.compactor_id")
        messages = _tuple_of(self.messages, Message, "Range.messages")
        object.__setattr__(
            self,
            "messages",
            tuple(
                _with_frozen_metadata(message, "Range.messages") for message in messages
            ),
        )
        _check_taint(self.taint, "Range.taint")

    def to_dict(self) -> Dict[str, Any]:
        """Write the shape a store holds; record_from_dict reads it back."""
        return {
            **super().to_dict(),
            "from_position": self.from_position,
            "to_position": self.to_position,
            "cause": self.cause,
            "messages": [
                _message_document(message, "Range.messages")
                for message in self.messages
            ],
            "compactor_id": self.compactor_id,
            "taint": self.taint.value,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Range":
        """Read what to_dict wrote.

        Raises:
            ConfigurationError: When a field is missing or refused.
        """
        what = cls.__name__
        return cls(
            from_position=_required(data, "from_position", what),
            to_position=_required(data, "to_position", what),
            cause=_required(data, "cause", what),
            messages=tuple(
                Message.from_dict(entry)
                for entry in _required_list(data, "messages", what)
            ),
            compactor_id=_required(data, "compactor_id", what),
            taint=_stored_taint(data, what),
            **_stamp_from(data, what),
        )


@dataclass(frozen=True)
class Compaction:
    """One change a Compactor asks of a view: a span of its groups and what reads there.

    start and stop index TranscriptView.groups, start included and stop not,
    so the span takes whole groups; equal, they name the place before group
    start. messages are what the view reads in the span's place, in order,
    and may be empty; a message carried from the span is the same object. A
    request or pinned group of the span they do not carry reads after them.
    cause names the change on the Range SessionLog.compact records for it.

    Raises:
        ConfigurationError: When start or stop is not an int from 0, stop is
            below start, messages is not a list or tuple of Message, or cause
            is outside the Range vocabulary.
    """

    start: int
    stop: int
    messages: Tuple[Message, ...] = ()
    cause: RangeCause = "compaction"

    def __post_init__(self) -> None:
        for name in ("start", "stop"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ConfigurationError(
                    f"Compaction.{name} must be a group index, an int from 0; "
                    f"got {type_name(value)}."
                )
        if self.stop < self.start:
            raise ConfigurationError(
                f"Compaction runs backwards: {self.start} to {self.stop}."
            )
        object.__setattr__(
            self, "messages", _tuple_of(self.messages, Message, "Compaction.messages")
        )
        if not exact_isinstance(self.cause, str) or self.cause not in _RANGE_CAUSES:
            raise ConfigurationError(
                f"Compaction.cause must be one of {sorted(_RANGE_CAUSES)}."
            )


@dataclass(frozen=True)
class Rewound(_RecordStamp, FairlibEvent):
    """The view returns to what it was when the log stood at to_position.

    Raises:
        ConfigurationError: When to_position is not a log position or runs past
            the record's own position.
    """

    to_position: int

    def __post_init__(self) -> None:
        super().__post_init__()
        _check_position(self.to_position, "Rewound.to_position")
        if 0 <= self.position < self.to_position:
            raise ConfigurationError(
                f"A Rewound cannot point past its own position: "
                f"{self.to_position} from {self.position}."
            )

    def to_dict(self) -> Dict[str, Any]:
        """Write the shape a store holds; record_from_dict reads it back."""
        return {**super().to_dict(), "to_position": self.to_position}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Rewound":
        """Read what to_dict wrote.

        Raises:
            ConfigurationError: When a field is missing or refused.
        """
        what = cls.__name__
        return cls(
            to_position=_required(data, "to_position", what), **_stamp_from(data, what)
        )


@dataclass(frozen=True)
class Reset(_RecordStamp, FairlibEvent):
    """The view empties. Earlier records stay in the log."""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Reset":
        """Read what to_dict wrote.

        Raises:
            ConfigurationError: When a field is missing or refused.
        """
        return cls(**_stamp_from(data, cls.__name__))


@dataclass(frozen=True)
class Status(_RecordStamp, FairlibEvent):
    """Where a session stood, with its metadata. The view skips it.

    Raises:
        ConfigurationError: When status is not a SessionStatus member, is
            PAUSED, which only the fold reads, or metadata is not a JSON object.
    """

    status: SessionStatus
    metadata: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not exact_isinstance(self.status, SessionStatus):
            raise ConfigurationError(
                f"Status.status must be a SessionStatus; got {type_name(self.status)}."
            )
        if self.status is SessionStatus.PAUSED:
            raise ConfigurationError(
                "A Status never holds paused: the records a log holds say a run paused."
            )
        if not exact_isinstance(self.metadata, Mapping):
            raise ConfigurationError(
                f"Status.metadata must be a mapping; got {type_name(self.metadata)}."
            )
        held = _frozen_json(self.metadata, "Status.metadata")
        object.__setattr__(self, "metadata", held)

    def to_dict(self) -> Dict[str, Any]:
        """Write the shape a store holds; record_from_dict reads it back."""
        return {
            **super().to_dict(),
            "status": self.status.value,
            "metadata": plain_containers(self.metadata, what="Status.metadata"),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Status":
        """Read what to_dict wrote.

        Raises:
            ConfigurationError: When a field is missing or refused.
        """
        what = cls.__name__
        raw = _required(data, "status", what)
        try:
            status = SessionStatus(raw)
        except ValueError as exc:
            raise ConfigurationError(
                "A stored Status names no SessionStatus member."
            ) from exc
        return cls(
            status=status,
            metadata=_required(data, "metadata", what),
            **_stamp_from(data, what),
        )


@dataclass(frozen=True)
class Pending(_RecordStamp, FairlibEvent):
    """A run's counters as of a settled tool step or a pause, and what each unsettled call needs.

    A top-level run writes one with each tool step it commits, naming no call,
    and one when it stops to wait, naming each call that has not settled. The
    view skips it, and the fold reads it to say what waits. A value that is
    not JSON stops one being built, generation_options included, so a run that
    cannot be saved never reads as saved.

    Raises:
        ConfigurationError: When run_state is not a RunState, its
            generation_options are not JSON, or calls holds anything but
            PendingCall.
    """

    run_state: RunState
    calls: Tuple[PendingCall, ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        if not exact_isinstance(self.run_state, RunState):
            raise ConfigurationError(
                f"Pending.run_state must be a RunState; got "
                f"{type_name(self.run_state)}."
            )
        _frozen_json(self.run_state.generation_options, "RunState.generation_options")
        calls = _tuple_of(self.calls, PendingCall, "Pending.calls")
        object.__setattr__(self, "calls", calls)

    def to_dict(self) -> Dict[str, Any]:
        """Write the shape a store holds; record_from_dict reads it back."""
        return {
            **super().to_dict(),
            "run_state": self.run_state.to_dict(),
            "calls": [call.to_dict() for call in self.calls],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Pending":
        """Read what to_dict wrote.

        Raises:
            ConfigurationError: When a field is missing or refused.
        """
        what = cls.__name__
        return cls(
            run_state=RunState.from_dict(_required(data, "run_state", what)),
            calls=tuple(
                PendingCall.from_dict(entry)
                for entry in _required_list(data, "calls", what)
            ),
            **_stamp_from(data, what),
        )


@dataclass(frozen=True)
class Answered(_RecordStamp, FairlibEvent):
    """One answer to a request. The view skips it, and the fold reads it.

    Raises:
        ConfigurationError: When response is not an InputResponse.
    """

    response: InputResponse

    def __post_init__(self) -> None:
        super().__post_init__()
        if not exact_isinstance(self.response, InputResponse):
            raise ConfigurationError(
                f"Answered.response must be an InputResponse; got "
                f"{type_name(self.response)}."
            )

    @property
    def request_id(self) -> str:
        """The id of the request this answers."""
        return self.response.request_id

    def to_dict(self) -> Dict[str, Any]:
        """Write the shape a store holds; record_from_dict reads it back."""
        return {**super().to_dict(), "response": self.response.to_dict()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Answered":
        """Read what to_dict wrote.

        Raises:
            ConfigurationError: When a field is missing or refused.
        """
        what = cls.__name__
        return cls(
            response=InputResponse.from_dict(_required(data, "response", what)),
            **_stamp_from(data, what),
        )


LogRecord = Union[Commit, Range, Rewound, Reset, Status, Pending, Answered]
"""One record of a session log."""

# Every record type, once. Both the wire form and SessionLog.append read this.
SESSION_RECORD_TYPES: Tuple[type, ...] = (
    Commit,
    Range,
    Rewound,
    Reset,
    Status,
    Pending,
    Answered,
)

_RECORD_TYPE_BY_NAME = {cls.__name__: cls for cls in SESSION_RECORD_TYPES}


def record_from_dict(data: Mapping[str, Any]) -> LogRecord:
    """Read one record from the shape its to_dict wrote.

    The format version is read first, since a later build may write a shape this
    build cannot read.

    Raises:
        ConfigurationError: When the document is not an object, its format version
            is malformed or newer than this build reads, its type names no
            record, or a field is missing or refused.
    """
    _check_format_version(
        _required(data, "format_version", "A stored record"), "A stored record"
    )
    name = _required(data, "type", "A stored record")
    if type(name) is not str or name not in _RECORD_TYPE_BY_NAME:
        raise ConfigurationError("A stored record's type names no session record.")
    return _RECORD_TYPE_BY_NAME[name].from_dict(data)
