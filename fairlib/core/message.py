"""Message, the conversation-turn dataclass, and the ReAct loop value types.

Thought, Action, Observation, FinalAnswer, and ToolCallBatch are the transient
objects the planner and agent loop exchange before a Message is committed.
"""

import base64
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

from fairlib.core.errors import ConfigurationError, PlannerParseError
from fairlib.core.limits import (
    exact_bytes,
    exact_isinstance,
    exact_str,
    exception_text,
)

# Conversation roles, matching the major provider APIs.
Role = Literal["user", "assistant", "system", "tool"]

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


@dataclass
class Message:
    """One conversation turn; the unit stored in an agent's memory."""

    role: Role
    """Who produced the message: system, user, assistant, or tool."""

    content: str
    """The message text; for a tool message, the tool's output."""

    tool_calls: Optional[List[Dict[str, Any]]] = None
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

    metadata: Dict[str, Any] = field(default_factory=dict)
    """Extra data such as timestamps, sources, or framework marker keys."""

    importance: Literal["pinned", "normal"] = "normal"
    """Pinned messages survive summarization verbatim in SummarizingMemory.

    Honored by SummarizingMemory.aget_history; the synchronous get_history
    fallback logs a warning and does not pin. WorkingMemory ignores it. The
    framework does not police over-pinning beyond a warning when pinned
    messages exceed 80 percent of max_history_length.
    """

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dict; also the stable JSON shape for session storage.

        Image bytes are encoded to base64 ASCII strings so the dict stays
        JSON-serializable; from_dict decodes them back to bytes.
        """
        data = asdict(self)
        data["images"] = [
            base64.b64encode(image).decode("ascii") for image in self.images
        ]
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
        }
        payload = {k: v for k, v in dict(data).items() if k in known}
        payload.setdefault("metadata", {})
        payload.setdefault("importance", "normal")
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


@dataclass
class Thought:
    """The planner's reasoning before it acts."""

    text: str


@dataclass
class Action:
    """A planner's decision to call one tool."""

    # Must match a name in the tool registry.
    tool_name: str

    # A string or structured object, depending on the tool's input schema.
    tool_input: Any

    # The provider's own tool_call_id for native tool-calling planners, so the
    # observation round-trips as an id-keyed result. Text planners leave it None.
    call_id: Optional[str] = None


@dataclass
class Observation:
    """The result of executing one tool."""

    tool_name: str
    tool_output: str


@dataclass
class FinalAnswer:
    """The agent's final response, ending the reasoning loop."""

    text: str


@dataclass(frozen=True)
class ToolCallBatch:
    """The tool calls a planner issued for one turn under one Thought.

    Every tool-calling turn is a batch, a single action being a batch of one.
    The agent loop dispatches the actions in order and commits exactly one
    observation per action, keeping the call/observation pairing balanced.
    """

    thought: Thought
    actions: Tuple[Action, ...]

    def __post_init__(self) -> None:
        # Coerce to tuple so a list from JSON parsing cannot be mutated after
        # construction, then enforce non-emptiness for every producer.
        object.__setattr__(self, "actions", tuple(self.actions))
        if not self.actions:
            raise PlannerParseError(
                "ToolCallBatch requires at least one action; got an empty batch."
            )
