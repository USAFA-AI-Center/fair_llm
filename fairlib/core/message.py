"""Message, the conversation-turn dataclass, and the ReAct loop value types.

Thought, Action, Observation, FinalAnswer, and ToolCallBatch are the transient
objects the planner and agent loop exchange before a Message is committed.
"""

import base64
from dataclasses import dataclass, field, fields
from enum import Enum
from types import MappingProxyType
from typing import Any, Dict, Literal, Mapping, Optional, Tuple, get_args

from fairlib.core.errors import ConfigurationError, PlannerParseError
from fairlib.core.json_utils import plain_data
from fairlib.core.limits import (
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

# Prefix on every observation message, trailing space included. Planners write
# it and memory sanitation keys call/observation pairing on it, so both sides
# share this one definition.
OBSERVATION_PREFIX = "Observation: "

# Metadata key stamped on every observation Message so memory can recognize
# observations structurally regardless of role. A role=system message that
# carries only OBSERVATION_PREFIX is also recognized, for saved histories.
OBSERVATION_MARKER_KEY = "fairlib.observation"

# Metadata key stamped on artifact re-ground messages. SummarizingMemory strips
# earlier messages carrying it before injecting a fresh one, so re-grounds
# replace rather than accumulate.
RE_GROUND_MARKER_KEY = "fairlib.re_grounded"

# Metadata key stamped on summary messages built by SummarizingMemory.
SUMMARY_MARKER_KEY = "fairlib.summary"

# Metadata key stamped only on the message carrying the summary body, to tell
# it apart from the paired acknowledgement turn.
SUMMARY_BODY_KEY = "fairlib.summary_body"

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
    change what memory stores. Values nested inside them are not copied.
    """

    role: Role
    """Who produced the message: system, user, assistant, or tool."""

    content: str
    """The message text; for a tool message, the tool's output."""

    tool_calls: Optional[Tuple[Any, ...]] = None
    """The tool calls the model requested, for native tool-calling APIs."""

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
            object.__setattr__(
                self, "tool_calls", _materialized(tuple, self.tool_calls, "tool_calls")
            )
        if exact_isinstance(self.images, (list, tuple)):
            object.__setattr__(
                self, "images", _materialized(tuple, self.images, "images")
            )

    def __reduce__(self) -> Tuple[Any, ...]:
        # A read-only mapping cannot be pickled or deep-copied, so a message
        # reduces to its constructor arguments with metadata as a plain dict.
        return (
            type(self),
            tuple(
                dict(self.metadata)
                if item.name == "metadata"
                else getattr(self, item.name)
                for item in fields(self)
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dict; also the stable JSON shape for session storage.

        Every field goes through plain_data, the dataclasses.asdict expansion
        that also reads the read-only metadata and writes an enum member as
        its value; tool_calls comes out as a list. Image bytes are encoded to
        base64 ASCII strings so the dict stays JSON-serializable; from_dict
        decodes them back to bytes.
        """
        data = {
            item.name: plain_data(getattr(self, item.name)) for item in fields(self)
        }
        if self.tool_calls is not None:
            data["tool_calls"] = list(data["tool_calls"])
        data["images"] = [
            base64.b64encode(image).decode("ascii") for image in self.images
        ]
        data["usage"] = self.usage.to_dict() if self.usage is not None else None
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Message":
        """Rehydrate a Message from to_dict output; unknown keys are ignored and missing ones default.

        Raises:
            ConfigurationError: When an images entry is neither base64
                text nor bytes, or the base64 text does not decode - the
                same type SessionRecord.from_dict and
                AgentCheckpoint.from_dict raise for a malformed persisted
                record, so one catch handles an unreadable session file.
        """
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
        payload = {k: v for k, v in dict(data).items() if k in known}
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
    session trace reproduces cost and truncation on its own.
    """

    text: str
    usage: Optional[Usage] = None


@dataclass(frozen=True)
class ToolCallBatch:
    """The tool calls a planner issued for one turn under one Thought.

    Every tool-calling turn is a batch, a single action being a batch of one.
    The agent loop dispatches the actions in order and commits exactly one
    observation per action, keeping the call/observation pairing balanced.
    """

    thought: Thought
    actions: Tuple[Action, ...]
    usage: Optional[Usage] = None

    def __post_init__(self) -> None:
        # Coerce to tuple so a list from JSON parsing cannot be mutated after
        # construction, then enforce non-emptiness for every producer.
        object.__setattr__(self, "actions", tuple(self.actions))
        if not self.actions:
            raise PlannerParseError(
                "ToolCallBatch requires at least one action; got an empty batch."
            )
