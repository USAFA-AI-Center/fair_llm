# <NOT_REVIEWED>
"""Message, the conversation-turn dataclass, and the ReAct loop value types.

Thought, Action, Observation, FinalAnswer, and ToolCallBatch are the transient
objects the planner and agent loop exchange before a Message is committed.
"""

import base64
from dataclasses import dataclass, field, fields
from enum import Enum
from types import MappingProxyType
from typing import (
    Any,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    get_args,
)

from fairlib.core._tool_call_data import plain_tool_call_data
from fairlib.core.errors import ConfigurationError, FairlibError, PlannerParseError
from fairlib.core.json_utils import MAX_QUOTED_KEY_CHARS, plain_data
from fairlib.core.limits import (
    bounded,
    exact_bytes,
    exact_isinstance,
    exact_str,
    exception_text,
    optional_float,
    optional_int,
    optional_str,
    type_name,
)

# Conversation roles, matching the major provider APIs.
Role = Literal["user", "assistant", "system", "tool"]

# The Role names as a set, for checking a role name read at run time.
ROLE_VOCABULARY: frozenset[str] = frozenset(get_args(Role))

# The text that opens every observation block, before its tool attribute. A
# text planner stops a reply where a line starts with it, and the key-value
# reader ends a turn there, so an observation the model writes itself never
# becomes part of its turn.
OBSERVATION_OPEN = "<observation"

# The block's closing tag, and how a result's own copy of it is written.
_OBSERVATION_CLOSE = "</observation"
_NEUTRALIZED_CLOSE = "<\\/observation"


def quoted_tool_name(tool_name: str) -> str:
    """A tool name as framework text quotes it to the model.

    The name is bounded to MAX_QUOTED_KEY_CHARS, since a name the registry
    did not resolve is model text, and each double quote or angle bracket in
    it is replaced with an underscore, so it cannot end an attribute or open
    or close a tag.
    """
    name = bounded(tool_name, MAX_QUOTED_KEY_CHARS)
    for char in '"<>':
        name = name.replace(char, "_")
    return name


def observation_text(tool_name: str, text: str) -> str:
    """The block one tool result reaches the model in.

    The block is <observation tool="NAME"> on its own line, the result text,
    and </observation> on its own line, so the model sees where the tool's
    output starts and ends. Any </observation in the text is written with a
    backslash before its slash, so a result cannot close its block early. The
    name is written as quoted_tool_name writes it.
    """
    name = quoted_tool_name(tool_name)
    body = exact_str(text).replace(_OBSERVATION_CLOSE, _NEUTRALIZED_CLOSE)
    return f'{OBSERVATION_OPEN} tool="{name}">\n{body}\n{_OBSERVATION_CLOSE}>'


# Metadata key stamped on every observation Message so memory recognizes an
# observation by the marker alone, whatever its role; the block text is never
# read for that. A session saved before the marker existed is stamped when it
# is loaded (SessionRecord.from_dict).
OBSERVATION_MARKER_KEY = "fairlib.observation"

# Metadata key stamped on a framework correction: the user-role turn the agent
# commits when a reply was cut off or could not be used, and the note it
# commits after a turn whose calls repeat earlier calls of the run with the
# same result. current_request_index skips it, so a correction is never read
# as the conversation's own request.
CORRECTION_MARKER_KEY = "fairlib.correction"

# Metadata key stamped on artifact re-ground messages. SummarizingMemory strips
# earlier messages carrying it before injecting a fresh one, so re-grounds
# replace rather than accumulate.
RE_GROUND_MARKER_KEY = "fairlib.re_grounded"

# Metadata key stamped on summary messages built by SummarizingMemory.
SUMMARY_MARKER_KEY = "fairlib.summary"

# Metadata key stamped only on the message carrying the summary body, to tell
# it apart from the paired acknowledgement turn.
SUMMARY_BODY_KEY = "fairlib.summary_body"

# The framework marker keys a message may carry, at most one per message. A
# caller-built user message carrying one of them is refused at the agent's
# entry point, so user text never claims a framework role. SUMMARY_BODY_KEY is
# not one: it rides beside SUMMARY_MARKER_KEY on the summary body only.
FRAMEWORK_MARKER_KEYS: Tuple[str, ...] = (
    OBSERVATION_MARKER_KEY,
    CORRECTION_MARKER_KEY,
    SUMMARY_MARKER_KEY,
    RE_GROUND_MARKER_KEY,
)

# The sentinel tool name a planner emits to declare the task complete. Code
# compares against this constant (case-insensitive, via the planner base).
FINAL_ANSWER_TOOL = "final_answer"


def _image_bytes(entry: Any) -> bytes:
    """Decode one images entry from a serialized or in-memory dict.

    Base64 text from a JSON round-trip decodes to bytes, and bytes-like
    values pass through. Anything else is malformed input refused on the
    typed channel; the bytes constructor is never called on an arbitrary
    value, because bytes(n) for an integer n silently manufactures an
    n-byte buffer instead of failing. Both accepted shapes materialize
    through the exact primitives in limits, so no subclass hook - a
    buffer or bytes dunder, or an ordinary encode override - is ever
    consulted on an untrusted value.
    """
    if exact_isinstance(entry, str):
        try:
            # b64decode reads its str argument through the value's own
            # encode method, an ordinary method lookup a subclass can
            # override to substitute content; exact_str materializes the
            # true character data first. validate=True refuses
            # non-alphabet characters instead of quietly discarding them
            # and decoding whatever remains.
            return base64.b64decode(exact_str(entry), validate=True)
        except ValueError as exc:
            raise ConfigurationError(
                "Message.from_dict: an images entry is not valid base64 text."
            ) from exc
    if exact_isinstance(entry, (bytes, bytearray, memoryview)):
        # exact_bytes reads the base type's own buffer, so a subclass
        # overriding a materialization hook cannot substitute content;
        # any read failure still lands on the typed channel.
        try:
            return exact_bytes(entry)
        except Exception as exc:
            raise ConfigurationError(
                "Message.from_dict: an images entry could not be read: "
                f"{exception_text(exc)}"
            ) from exc
    raise ConfigurationError(
        f"Message.from_dict: an images entry is {type(entry).__name__}; "
        "expected base64 text or bytes."
    )


def _json_lists(value: Any) -> Any:
    """Return a read-only tool call entry as JSON data: mappings as dicts, tuples as lists."""
    if exact_isinstance(value, (dict, MappingProxyType)):
        return {key: _json_lists(item) for key, item in value.items()}
    if exact_isinstance(value, (list, tuple)):
        return [_json_lists(item) for item in value]
    return value


def _read_only(value: Any, active: Optional[Set[int]] = None) -> Any:
    """Return plain data with every dict as a read-only mapping and every list as a tuple.

    Raises:
        ConfigurationError: When a container holds itself, directly or
            through another, or nests too deep to copy.
    """
    if not exact_isinstance(value, (dict, list, tuple)):
        return value
    active = set() if active is None else active
    if id(value) in active:
        raise ConfigurationError(
            "Message tool_calls: an entry holds a container that contains itself."
        )
    active.add(id(value))
    try:
        if exact_isinstance(value, dict):
            return MappingProxyType(
                {key: _read_only(item, active) for key, item in value.items()}
            )
        return tuple([_read_only(item, active) for item in value])
    except RecursionError as exc:
        raise ConfigurationError(
            "Message tool_calls: an entry nests too deep to copy."
        ) from exc
    finally:
        active.discard(id(value))


def _materialized(factory: Any, value: Any, field_name: str) -> Any:
    """Copy a caller container with factory, refusing any failure on the typed channel.

    The copy runs the container's own iteration methods, so a subclass
    that overrides them cannot raise past the Message boundary raw.
    """
    try:
        return factory(value)
    except Exception as exc:
        raise ConfigurationError(
            f"Message {field_name} could not be read: {exception_text(exc)}"
        ) from exc


class DoneReason(Enum):
    """Why a provider stopped generating, normalized across providers.

    This is the success-path stop reason on a returned message, distinct
    from StreamFinishReason (how a fairlib stream terminated) and from
    DegradedResponse.Kind.CONTEXT_LENGTH (the error path when a request
    exceeds the window). A provider's own string is kept verbatim in
    Usage.raw_done_reason; this enum is the value code branches on, so a
    length truncation is recognizable without matching provider text.
    """

    STOP = "stop"
    LENGTH = "length"
    TOOL_CALLS = "tool_calls"
    CONTENT_FILTER = "content_filter"
    OTHER = "other"


@dataclass(frozen=True)
class Usage:
    """Per-call telemetry an adapter reports for one model response.

    Every field is optional and comes from the provider's own accounting:
    a hosted backend reports it in its response, a runtime that executes
    the model in-process measures it with the model's own tokenizer. A
    value the backend does not supply is None rather than estimated. The
    counts and duration make cross-provider cost and latency comparison
    possible; done_reason turns a silent truncation (a 200 response with
    empty content because the model overran its window) into an
    observable, typed signal.
    """

    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_duration_ms: Optional[float] = None
    model: Optional[str] = None
    done_reason: Optional[DoneReason] = None
    raw_done_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-ready dict; done_reason becomes its string value."""
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_duration_ms": self.total_duration_ms,
            "model": self.model,
            "done_reason": self.done_reason.value
            if self.done_reason is not None
            else None,
            "raw_done_reason": self.raw_done_reason,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Usage":
        """Rehydrate from to_dict output; an unknown done_reason maps to OTHER.

        Raises:
            ConfigurationError: When usage is not a mapping - the same
                type Message.from_dict raises for a malformed persisted
                record, so one catch handles an unreadable session file.
        """
        if not exact_isinstance(data, dict):
            raise ConfigurationError(
                f"Usage.from_dict: usage is {type(data).__name__}; expected a mapping."
            )
        raw = data.get("done_reason")
        text = optional_str(raw)
        if raw is None:
            done_reason = None
        elif text is None:
            # A non-string done_reason is a tampered record; it is still a
            # stop reason of unknown kind, so it is kept as OTHER without
            # asking the value to render itself.
            done_reason = DoneReason.OTHER
        else:
            try:
                done_reason = DoneReason(exact_str(text))
            except ValueError:
                # A provider string fairlib does not normalize is still a
                # stop reason; keep it as OTHER and preserve the raw text.
                done_reason = DoneReason.OTHER
        # The record is untrusted persisted data; each scalar is kept only
        # when it already is its slot's type and dropped to None otherwise,
        # so a tampered record cannot smuggle a non-scalar into a field
        # later code trusts, the same drop-not-coerce rule the adapters use.
        return cls(
            prompt_tokens=optional_int(data.get("prompt_tokens")),
            completion_tokens=optional_int(data.get("completion_tokens")),
            total_duration_ms=optional_float(data.get("total_duration_ms")),
            model=optional_str(data.get("model")),
            done_reason=done_reason,
            raw_done_reason=optional_str(data.get("raw_done_reason")),
        )


@dataclass(frozen=True)
class Message:
    """One conversation turn; the unit stored in an agent's memory.

    A Message is immutable: build a changed copy with
    dataclasses.replace(message, content=...). metadata is a read-only
    mapping over a private copy and tool_calls a tuple, so no holder of a
    message (an event subscriber, a lifecycle hook, a memory reader) can
    add, remove or replace a metadata key or a tool call memory stores.
    Values nested inside metadata are not copied; tool_calls entries are
    copied and stored read-only.
    """

    role: Role
    """Who produced the message: system, user, assistant, or tool."""

    content: str
    """The message text; for a tool message, the tool's output."""

    tool_calls: Optional[Tuple[Any, ...]] = None
    """The tool calls an assistant turn carries, for native tool turns.

    Each entry is the mapping {"id": str, "type": "function", "function":
    {"name": str, "arguments": mapping}}; arguments is a mapping, and an
    adapter whose provider wants a JSON string converts it at its own wire.
    Entries are copied when the message is built and stored read-only, and
    are plain JSON data or the message is refused with ConfigurationError
    when it is built: a value that is not JSON data, a float that is not
    finite, a key that is not a str, a container that contains itself, or
    arguments nested deeper than MAX_JSON_DEPTH containers.
    tool_turn_violation states the shape and the pairing rule.
    """

    name: Optional[str] = None
    """The tool that produced the content; set only on tool messages."""

    tool_call_id: Optional[str] = None
    """Links a tool result to the assistant tool call that requested it."""

    images: Tuple[bytes, ...] = field(default=(), repr=False)
    """Raw image payloads riding on this turn, such as JPEG or PNG bytes.

    Images are first-class message data, never a metadata convention, so
    adapters can lift them into whatever shape their provider expects and
    the conformance suite can observe the carriage. Excluded from repr
    because a frame-sized image would dump binary noise into any log line
    that renders the message.
    """

    metadata: Mapping[str, Any] = field(default_factory=dict)
    """Extra data such as timestamps, sources, or framework marker keys.

    Read-only; build a changed copy with
    dataclasses.replace(message, metadata={**message.metadata, key: value}).
    """

    importance: Literal["pinned", "normal"] = "normal"
    """Pinned messages survive summarization verbatim in SummarizingMemory.

    Honored by SummarizingMemory.aget_history; the synchronous get_history
    fallback logs a warning and does not pin. WorkingMemory ignores it. The
    framework does not police over-pinning beyond a warning when pinned
    messages exceed 80 percent of max_history_length.
    """

    usage: Optional["Usage"] = None
    """Per-call telemetry the adapter reported for this response, or None.

    Populated on the message an adapter returns when the provider reports
    a usage block (token counts, duration, stop reason); None on messages
    a caller builds and on backends that report nothing. First-class
    message data, never a metadata convention, so the conformance suite
    and downstream cost accounting can observe it.
    """

    def __post_init__(self) -> None:
        metadata = {} if self.metadata is None else self.metadata
        if not exact_isinstance(metadata, (Mapping,)):
            raise ConfigurationError(
                f"Message metadata is {type_name(metadata)}; expected a mapping."
            )
        object.__setattr__(
            self,
            "metadata",
            MappingProxyType(_materialized(dict, metadata, "metadata")),
        )
        if self.tool_calls is not None:
            if not exact_isinstance(self.tool_calls, (list, tuple)):
                raise ConfigurationError(
                    f"Message tool_calls is {type_name(self.tool_calls)}; "
                    "expected a list."
                )
            # Each entry is copied through plain_data, read as JSON data by
            # the walk a request to a model that declares control-token texts
            # reads it with (so a turn no request could carry is refused
            # here, once, not on each later request),
            # and stored read-only, so no holder of the message can change
            # the calls memory stores. Whether two keys read alike once a
            # model's control-token texts are made inert depends on the
            # model, so that is decided when a request is built for it.
            entries = _materialized(tuple, self.tool_calls, "tool_calls")
            object.__setattr__(
                self,
                "tool_calls",
                tuple(
                    _read_only(
                        plain_tool_call_data(
                            plain_data(entry), f"Message tool_calls[{number}]", str
                        )
                    )
                    for number, entry in enumerate(entries)
                ),
            )
        if exact_isinstance(self.images, (list, tuple)):
            object.__setattr__(
                self, "images", _materialized(tuple, self.images, "images")
            )

    def __reduce__(self) -> Tuple[Any, ...]:
        # A read-only mapping cannot be pickled or deep-copied, so a message
        # reduces to its constructor arguments with metadata as a plain dict
        # and tool_calls as plain data.
        def argument(name: str) -> Any:
            if name == "metadata":
                return dict(self.metadata)
            if name == "tool_calls" and self.tool_calls is not None:
                return plain_data(self.tool_calls)
            return getattr(self, name)

        return (type(self), tuple(argument(item.name) for item in fields(self)))

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dict; also the stable JSON shape for session storage.

        Every field goes through plain_data, the dataclasses.asdict expansion
        that also reads the read-only metadata and writes an enum member as
        its value; tool_calls comes out as a list of JSON objects, its
        read-only mappings as dicts and its tuples as lists. Image bytes are
        encoded to base64 ASCII strings so the dict stays JSON-serializable;
        from_dict decodes them back to bytes.
        """
        data = {
            item.name: plain_data(getattr(self, item.name)) for item in fields(self)
        }
        if self.tool_calls is not None:
            data["tool_calls"] = [_json_lists(entry) for entry in self.tool_calls]
        data["images"] = [
            base64.b64encode(image).decode("ascii") for image in self.images
        ]
        data["usage"] = self.usage.to_dict() if self.usage is not None else None
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Message":
        """Rehydrate a Message from to_dict output; unknown keys are ignored and missing ones default.

        Raises:
            ConfigurationError: When data is not a Mapping or cannot be
                read, role or content is missing or not a str, or an images
                entry is neither base64 text nor bytes, or the base64 text
                does not decode - the same type SessionRecord.from_dict and
                AgentCheckpoint.from_dict raise for a malformed persisted
                record, so one catch handles an unreadable session file.
        """
        if not exact_isinstance(data, Mapping):
            raise ConfigurationError(
                f"Message.from_dict: the message is {type_name(data)}, not an object."
            )
        try:
            entry = dict(data)
        except FairlibError:
            raise
        except Exception as exc:
            raise ConfigurationError(
                f"Message.from_dict: the message could not be read: {exception_text(exc)}"
            ) from exc
        for name in ("role", "content"):
            if name not in entry:
                raise ConfigurationError(
                    f"Message.from_dict: the message has no {name}."
                )
            if type(entry[name]) is not str:
                raise ConfigurationError(
                    f"Message.from_dict: the message's {name} is "
                    f"{type_name(entry[name])}, not a str."
                )
        known = {
            "role",
            "content",
            "tool_calls",
            "name",
            "tool_call_id",
            "images",
            "metadata",
            "importance",
            "usage",
        }
        payload = {k: v for k, v in entry.items() if k in known}
        payload.setdefault("metadata", {})
        payload.setdefault("importance", "normal")
        # Usage is absent on old sessions and on caller-built messages;
        # either way it rehydrates to None rather than failing.
        raw_usage = payload.get("usage")
        payload["usage"] = Usage.from_dict(raw_usage) if raw_usage is not None else None
        # Images arrive as base64 text from a JSON round-trip or as raw
        # bytes from an in-memory dict; both land as a tuple of bytes,
        # and anything else is refused as malformed input.
        raw_images = payload.get("images", ())
        if raw_images is None:
            raw_images = ()
        if not exact_isinstance(raw_images, (list, tuple)):
            raise ConfigurationError(
                f"Message.from_dict: images is {type(raw_images).__name__}; "
                "expected a list of base64 text or bytes entries."
            )
        payload["images"] = tuple(_image_bytes(entry) for entry in raw_images)
        return cls(**payload)


# ReAct loop value types, exchanged between the planner and the agent loop.


@dataclass(frozen=True)
class Thought:
    """The planner's reasoning before it acts."""

    text: str


@dataclass(frozen=True)
class Action:
    """A planner's decision to call one tool."""

    # Must match a name in the tool registry.
    tool_name: str

    # A string or structured object, depending on the tool's input schema.
    tool_input: Any

    # The provider's own tool_call_id for native tool-calling planners, so the
    # observation round-trips as an id-keyed result. Text planners leave it None.
    call_id: Optional[str] = None


@dataclass(frozen=True)
class Observation:
    """The result of executing one tool."""

    tool_name: str
    tool_output: str


@dataclass(frozen=True)
class FinalAnswer:
    """The agent's final response, ending the reasoning loop.

    usage is the provider usage record of the model call that produced
    the answer, when the planner had one; the stored turn carries it so a
    session trace reproduces cost and truncation on its own. raw_text is
    the reply text the model returned that the answer was parsed from, when
    the planner had one; it plays no part in equality or repr.
    """

    text: str
    usage: Optional[Usage] = None
    raw_text: Optional[str] = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class ToolCallBatch:
    """The tool calls a planner issued for one turn under one Thought.

    Every tool-calling turn is a batch, a single action being a batch of one.
    The agent loop dispatches the actions in order and commits exactly one
    observation per action, keeping the call/observation pairing balanced.
    raw_text is the reply text the model returned that the batch was parsed
    from, when the planner had one; a refusal of the batch quotes it. It
    plays no part in equality or repr.
    """

    thought: Thought
    actions: Tuple[Action, ...]
    usage: Optional[Usage] = None
    raw_text: Optional[str] = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        # Coerce to tuple so a list from JSON parsing cannot be mutated after
        # construction, then enforce non-emptiness for every producer.
        object.__setattr__(self, "actions", tuple(self.actions))
        if not self.actions:
            raise PlannerParseError(
                "ToolCallBatch requires at least one action; got an empty batch."
            )


def has_marker(message: Message, key: str) -> bool:
    """Whether message carries the framework marker key set to exactly True.

    Markers are metadata the framework writes and are never parsed from
    content; a truthy value that is not the bool True does not count, so a
    value's own truth method never runs. Every framework reader of a marker
    goes through this one read.
    """
    return message.metadata.get(key) is True


def current_request_index(messages: Sequence[Message]) -> Optional[int]:
    """Return the index of the request of the turn in progress, or None.

    The request is the latest user message the conversation itself supplied.
    Messages the framework writes in the user role (a tool observation, an
    agent correction, a compaction summary exchange, a re-grounded artifact)
    carry a framework marker, read through has_marker, and are never the
    request. A memory that bounds its history keeps this message verbatim, at
    its place in the returned history.
    """
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.role != "user":
            continue
        if any(has_marker(message, key) for key in FRAMEWORK_MARKER_KEYS):
            continue
        return index
    return None


def coalesce_user_turns(messages: Sequence[Message]) -> List[Message]:
    """Join each run of adjacent user messages into one user message.

    The joined message carries the contents joined by one blank line and the
    images of the run in order; its metadata is empty, its importance
    normal, and it has no name, tool_calls, tool_call_id or usage. A run of
    one is returned as the same object, other roles and the order are
    untouched, and the input is never mutated. This works on the list sent to
    a model, never on memory, which keeps the separate marked messages. The
    join adds no boundary a reader could recover from the text, so nothing in
    fairlib parses a joined turn back apart.
    """
    joined: List[Message] = []
    run: List[Message] = []

    def close_run() -> None:
        if len(run) == 1:
            joined.append(run[0])
        elif run:
            joined.append(
                Message(
                    role="user",
                    content="\n\n".join(message.content for message in run),
                    images=tuple(image for message in run for image in message.images),
                )
            )
        run.clear()

    for message in messages:
        if message.role == "user":
            run.append(message)
            continue
        close_run()
        joined.append(message)
    close_run()
    return joined


def _entry_violation(entry: Any) -> Optional[str]:
    """The first rule a tool_calls entry breaks, or None for a well-formed entry."""
    if not exact_isinstance(entry, Mapping):
        return f"a tool_calls entry is {type_name(entry)}, not a mapping"
    call_id = entry.get("id")
    if type(call_id) is not str or not call_id:
        return "a tool_calls entry has no non-empty str id"
    kind = entry.get("type")
    if type(kind) is not str or kind != "function":
        return "a tool_calls entry's type is not 'function'"
    function = entry.get("function")
    if not exact_isinstance(function, Mapping):
        return "a tool_calls entry's function is not a mapping"
    name = function.get("name")
    if type(name) is not str or not name:
        return "a tool_calls entry's function has no non-empty str name"
    if not exact_isinstance(function.get("arguments"), Mapping):
        return "a tool_calls entry's function arguments are not a mapping"
    return None


def tool_turn_violation(messages: Sequence[Message]) -> Optional[str]:
    """Return the first native tool-turn rule the messages break, or None.

    A tool_calls entry on an assistant message is the mapping
    {"id": str, "type": "function", "function": {"name": str, "arguments":
    mapping}}. A role "tool" message carries a non-empty str tool_call_id
    equal to the id of an entry on the nearest preceding assistant message,
    with only role "tool" messages between them. The ids of one assistant
    message are distinct, and each is answered at most once. The text names
    the index of the offending message and the rule. An assistant call left
    unanswered is not a violation here; the provider or the template
    refuses it.
    """
    open_ids: Set[str] = set()
    answered: Set[str] = set()
    for index, message in enumerate(messages):
        if message.role == "assistant":
            answered = set()
            ids: Set[str] = set()
            for entry in message.tool_calls or ():
                violation = _entry_violation(entry)
                if violation is not None:
                    return f"message {index}: {violation}"
                call_id = exact_str(entry["id"])
                if call_id in ids:
                    return f"message {index}: two tool_calls entries share one id"
                ids.add(call_id)
            open_ids = ids
        elif message.role == "tool":
            call_id = message.tool_call_id
            if type(call_id) is not str or not call_id:
                return f"message {index}: a role 'tool' message has no tool_call_id"
            if call_id in answered:
                return f"message {index}: a second answer to one tool_calls entry"
            if call_id not in open_ids:
                return (
                    f"message {index}: the tool_call_id matches no tool_calls "
                    "entry of the nearest preceding assistant message"
                )
            answered.add(call_id)
        else:
            open_ids = set()
            answered = set()
    return None
