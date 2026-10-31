# <NOT_REVIEWED>
"""Message, the conversation turn, its content blocks, and the ReAct loop value types.

A Message holds a tuple of blocks: TextBlock, MediaBlock, ThinkingBlock,
ToolCallBlock and ToolResultBlock. Thought, Action, Observation, FinalAnswer,
and ToolCallBatch are the transient objects the planner and agent loop exchange
before a Message is committed.
"""

import base64
from dataclasses import dataclass, field, replace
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
    Union,
    cast,
    get_args,
)

from fairlib.core._tool_call_data import plain_tool_call_data
from fairlib.core.errors import (
    ConfigurationError,
    FairlibError,
    InvalidAgentInputError,
    PlannerParseError,
)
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


# The sentinel tool name a planner emits to declare the task complete. Code
# compares against this constant (case-insensitive, via the planner base).
FINAL_ANSWER_TOOL = "final_answer"


def _media_bytes(entry: Any) -> bytes:
    """Decode the data of one media block read from a serialized or in-memory dict.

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
                "Message.from_dict: a media block's data is not valid base64 text."
            ) from exc
    return _exact_media_bytes(entry, "Message.from_dict: a media block's data")


def _exact_media_bytes(entry: Any, what: str) -> bytes:
    """Return a bytes-like value as exact bytes, refusing anything else, typed.

    exact_bytes reads the base type's own buffer, so a subclass overriding a
    materialization hook cannot substitute content; any read failure still
    lands on the typed channel.
    """
    if not exact_isinstance(entry, (bytes, bytearray, memoryview)):
        raise ConfigurationError(f"{what} is {type_name(entry)}; expected bytes.")
    try:
        return exact_bytes(entry)
    except Exception as exc:
        raise ConfigurationError(
            f"{what} could not be read: {exception_text(exc)}"
        ) from exc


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
        raise ConfigurationError("A tool call holds a container that contains itself.")
    active.add(id(value))
    try:
        if exact_isinstance(value, dict):
            return MappingProxyType(
                {key: _read_only(item, active) for key, item in value.items()}
            )
        return tuple([_read_only(item, active) for item in value])
    except RecursionError as exc:
        raise ConfigurationError(
            "A tool call's arguments nest too deep to copy."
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


def _exact_text(value: Any, what: str) -> str:
    """Return value as its exact str, refusing anything that is not text, typed."""
    if not exact_isinstance(value, str):
        raise ConfigurationError(f"{what} is {type_name(value)}, not a str.")
    return exact_str(value)


def _optional_text(value: Any, what: str) -> Optional[str]:
    """Return value as its exact str, or None for None; anything else is refused."""
    return None if value is None else _exact_text(value, what)


@dataclass(frozen=True)
class TextBlock:
    """Text in a message.

    Raises:
        ConfigurationError: When text is not a str.
    """

    text: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", _exact_text(self.text, "TextBlock text"))


@dataclass(frozen=True)
class MediaBlock:
    """Bytes in a message, an image, audio or a document, with their media type.

    data is left out of repr, because a frame-sized image would dump binary
    noise into any log line that renders the message.

    Raises:
        ConfigurationError: When media_type is not a non-empty str, or data
            is not bytes-like.
    """

    media_type: str
    data: bytes = field(repr=False)

    def __post_init__(self) -> None:
        media_type = _exact_text(self.media_type, "MediaBlock media_type")
        if not media_type:
            raise ConfigurationError("MediaBlock media_type is empty.")
        object.__setattr__(self, "media_type", media_type)
        object.__setattr__(
            self, "data", _exact_media_bytes(self.data, "MediaBlock data")
        )


@dataclass(frozen=True)
class ThinkingBlock:
    """A model's reasoning, kept apart from its reply text.

    token is an opaque value the provider returned with the reasoning, or
    None. An adapter writes it and reads it back when it sends the turn
    again; nothing above the adapters reads it, and it is left out of repr.

    Raises:
        ConfigurationError: When text is not a str, or token is neither a
            str nor None.
    """

    text: str
    token: Optional[str] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", _exact_text(self.text, "ThinkingBlock text"))
        object.__setattr__(
            self, "token", _optional_text(self.token, "ThinkingBlock token")
        )


@dataclass(frozen=True)
class ToolCallBlock:
    """One tool call an assistant turn carries, for native tool turns.

    arguments is a mapping, and an adapter whose provider wants a JSON string
    converts it at its own wire. The call is copied when the block is built and
    stored read-only, each mapping as a read-only mapping and each list as a
    tuple, so no holder of a message can change the calls memory stores. It is
    plain JSON data or the block is refused when it is built; that is the walk
    a request to a model that declares control-token texts reads it with, so a
    turn no request could carry is refused here, once. tool_turn_violation
    states the shape a request needs and the pairing rule.

    Raises:
        ConfigurationError: For a value that is not JSON data, a float that
            is not finite, a key that is not a str, a container that contains
            itself, or arguments nested deeper than MAX_JSON_DEPTH containers.
    """

    id: str
    name: str
    arguments: Mapping[str, Any]

    def __post_init__(self) -> None:
        walked = plain_tool_call_data(
            plain_data(
                {
                    "id": self.id,
                    "function": {"name": self.name, "arguments": self.arguments},
                }
            ),
            "ToolCallBlock",
            str,
        )
        object.__setattr__(self, "id", walked["id"])
        object.__setattr__(self, "name", walked["function"]["name"])
        object.__setattr__(
            self, "arguments", _read_only(walked["function"]["arguments"])
        )

    def __reduce__(self) -> Tuple[Any, ...]:
        # A read-only mapping cannot be pickled or deep-copied.
        return (type(self), (self.id, self.name, plain_data(self.arguments)))


@dataclass(frozen=True)
class ToolResultBlock:
    """One tool's result, answering the call whose id it holds.

    tool_call_id is None on a result no assistant call asked for, such as a
    worker's summary on a communicator; a model request refuses it, and
    tool_turn_violation states that rule. name is the tool that produced the
    result, or None.

    Raises:
        ConfigurationError: When content is not a str, or tool_call_id or
            name is neither a str nor None.
    """

    tool_call_id: Optional[str]
    name: Optional[str]
    content: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "tool_call_id",
            _optional_text(self.tool_call_id, "ToolResultBlock tool_call_id"),
        )
        object.__setattr__(
            self, "name", _optional_text(self.name, "ToolResultBlock name")
        )
        object.__setattr__(
            self, "content", _exact_text(self.content, "ToolResultBlock content")
        )


# One piece of a message's content.
Block = Union[TextBlock, MediaBlock, ThinkingBlock, ToolCallBlock, ToolResultBlock]

_BLOCK_TYPES = (TextBlock, MediaBlock, ThinkingBlock, ToolCallBlock, ToolResultBlock)

# Message.to_dict writes each block as an object whose "type" key is its tag.
_TEXT = "text"
_MEDIA = "media"
_THINKING = "thinking"
_TOOL_CALL = "tool_call"
_TOOL_RESULT = "tool_result"

# Keys of a message document older than blocks. Message.from_dict refuses them;
# SessionRecord.from_dict drops them from an older record.
_RETIRED_MESSAGE_KEYS = ("tool_calls", "name", "tool_call_id", "images")


def _block_to_dict(block: Block) -> Dict[str, Any]:
    """The JSON object one block is written as."""
    if isinstance(block, TextBlock):
        return {"type": _TEXT, "text": block.text}
    if isinstance(block, MediaBlock):
        return {
            "type": _MEDIA,
            "media_type": block.media_type,
            "data": base64.b64encode(block.data).decode("ascii"),
        }
    if isinstance(block, ThinkingBlock):
        return {"type": _THINKING, "text": block.text, "token": block.token}
    if isinstance(block, ToolCallBlock):
        return {
            "type": _TOOL_CALL,
            "id": block.id,
            "name": block.name,
            "arguments": _json_lists(block.arguments),
        }
    return {
        "type": _TOOL_RESULT,
        "tool_call_id": block.tool_call_id,
        "name": block.name,
        "content": block.content,
    }


def _block_from_dict(entry: Any) -> Block:
    """Build one block from the JSON object _block_to_dict wrote, refusing anything else.

    Raises:
        ConfigurationError: When entry is not an object, its type is missing
            or names no block, a key the block needs is missing, or the block
            refuses a value.
    """
    if not exact_isinstance(entry, Mapping):
        raise ConfigurationError(
            f"Message.from_dict: a content entry is {type_name(entry)}, not an object."
        )
    data = _materialized(dict, entry, "content entry")
    kind = data.get("type")
    if type(kind) is not str:
        raise ConfigurationError("Message.from_dict: a content entry has no type.")
    if kind not in _BLOCK_KEYS:
        raise ConfigurationError(
            f"Message.from_dict: a content entry's type {bounded(kind, 40)!r} "
            "names no block."
        )
    for key in _BLOCK_KEYS[kind]:
        if key not in data:
            raise ConfigurationError(f"Message.from_dict: a {kind} block has no {key}.")
    if kind == _TEXT:
        return TextBlock(data["text"])
    if kind == _MEDIA:
        return MediaBlock(data["media_type"], _media_bytes(data["data"]))
    if kind == _THINKING:
        return ThinkingBlock(data["text"], data.get("token"))
    if kind == _TOOL_CALL:
        return ToolCallBlock(data["id"], data["name"], data["arguments"])
    return ToolResultBlock(data.get("tool_call_id"), data.get("name"), data["content"])


# The keys each block must carry in its JSON object.
_BLOCK_KEYS: Dict[str, Tuple[str, ...]] = {
    _TEXT: ("text",),
    _MEDIA: ("media_type", "data"),
    _THINKING: ("text",),
    _TOOL_CALL: ("id", "name", "arguments"),
    _TOOL_RESULT: ("content",),
}


class Provenance(Enum):
    """Which part of the framework wrote a message.

    A message has one origin or none: Message.provenance is None on a turn the
    conversation itself supplied, and one of these on a turn the framework
    wrote, whatever role it is stored in.

    OBSERVATION is a tool's result, in either shape, as the agent commits it.
    CORRECTION is a user-role turn the agent commits when a reply was cut off
    or could not be used, or after a turn whose calls repeat earlier calls of
    the run with the same result. SUMMARY is a turn of a compaction summary
    exchange. RE_GROUND is an artifact re-read after compaction, which replaces
    an earlier one rather than accumulating.
    """

    OBSERVATION = "observation"
    CORRECTION = "correction"
    SUMMARY = "summary"
    RE_GROUND = "re_ground"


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


def _provenance_from_wire(value: Any) -> Optional[Provenance]:
    """The member a message document names, None for null, refusing anything else."""
    if value is None:
        return None
    if type(value) is str:
        try:
            return Provenance(value)
        except ValueError:
            pass
    raise ConfigurationError(
        "Message.from_dict: the message's provenance names no Provenance member."
    )


@dataclass(frozen=True)
class Message:
    """One conversation turn; the unit stored in an agent's memory.

    The content is a tuple of blocks. A turn of plain text is one line with
    Message.user, Message.system or Message.assistant, and a tool's result with
    Message.tool_result; a turn holding anything else passes its blocks to the
    constructor. A plain string in content is refused: text goes in a block.

    A Message is immutable: build a changed copy with
    dataclasses.replace(message, content=...), or message.with_text(text) to
    change only its text. metadata is a read-only mapping over a private copy
    and content a tuple of frozen blocks, so no holder of a message (an event
    subscriber, a lifecycle hook, a memory reader) can add, remove or replace a
    metadata key or a block memory stores. Values nested inside metadata are
    not copied.

    Raises:
        ConfigurationError: When metadata is not a mapping, provenance is
            neither a Provenance member nor None, content is not a list or tuple
            of blocks, or content holds more than one ToolResultBlock: a turn
            answers one call, so each result is its own role "tool" message.
    """

    role: Role
    """Who produced the message: system, user, assistant, or tool."""

    content: Tuple[Block, ...]
    """The blocks of this turn, in order; read its text with Message.text."""

    metadata: Mapping[str, Any] = field(default_factory=dict)
    """The caller's own data, such as timestamps or sources.

    fairlib reads no key of it to tell what a message is. Read-only; build a
    changed copy with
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

    provenance: Optional[Provenance] = None
    """Which part of the framework wrote this turn, or None if the conversation did."""

    def __post_init__(self) -> None:
        if self.provenance is not None and not exact_isinstance(
            self.provenance, Provenance
        ):
            raise ConfigurationError(
                f"Message provenance is {type_name(self.provenance)}; expected a "
                "Provenance member or None."
            )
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
        if exact_isinstance(self.content, str):
            raise ConfigurationError(
                "Message content is a str; build a text turn with Message.user, "
                "Message.system or Message.assistant, or pass a tuple of blocks."
            )
        if not exact_isinstance(self.content, (list, tuple)):
            raise ConfigurationError(
                f"Message content is {type_name(self.content)}; expected a tuple "
                "of blocks."
            )
        blocks = _materialized(tuple, self.content, "content")
        for number, block in enumerate(blocks):
            if not exact_isinstance(block, _BLOCK_TYPES):
                raise ConfigurationError(
                    f"Message content[{number}] is {type_name(block)}, not a block."
                )
        if sum(1 for block in blocks if exact_isinstance(block, ToolResultBlock)) > 1:
            raise ConfigurationError(
                "Message content holds more than one ToolResultBlock; each tool "
                'result is its own role "tool" message.'
            )
        object.__setattr__(self, "content", blocks)

    @classmethod
    def user(
        cls,
        text: str,
        *,
        metadata: Optional[Mapping[str, Any]] = None,
        importance: Literal["pinned", "normal"] = "normal",
        provenance: Optional[Provenance] = None,
    ) -> "Message":
        """A user turn holding text."""
        return cls(
            role="user",
            content=(TextBlock(text),),
            metadata={} if metadata is None else metadata,
            importance=importance,
            provenance=provenance,
        )

    @classmethod
    def system(
        cls,
        text: str,
        *,
        metadata: Optional[Mapping[str, Any]] = None,
        importance: Literal["pinned", "normal"] = "normal",
    ) -> "Message":
        """A system turn holding text."""
        return cls(
            role="system",
            content=(TextBlock(text),),
            metadata={} if metadata is None else metadata,
            importance=importance,
        )

    @classmethod
    def assistant(
        cls,
        text: str,
        *,
        metadata: Optional[Mapping[str, Any]] = None,
        importance: Literal["pinned", "normal"] = "normal",
        usage: Optional["Usage"] = None,
        provenance: Optional[Provenance] = None,
    ) -> "Message":
        """An assistant turn holding text, with the telemetry of the call that made it."""
        return cls(
            role="assistant",
            content=(TextBlock(text),),
            metadata={} if metadata is None else metadata,
            importance=importance,
            usage=usage,
            provenance=provenance,
        )

    @classmethod
    def tool_result(
        cls,
        tool_call_id: Optional[str],
        text: str,
        *,
        name: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> "Message":
        """A role "tool" turn holding one tool's result (see ToolResultBlock)."""
        return cls(
            role="tool",
            content=(ToolResultBlock(tool_call_id, name, text),),
            metadata={} if metadata is None else metadata,
        )

    @property
    def text(self) -> str:
        """The turn's text, and what a reader of a message's words reads.

        It joins, in block order with nothing between them, the text of each
        TextBlock and the content of the ToolResultBlock, so for a tool
        message it is the tool's result. It is empty on a turn holding neither.
        Media, thinking and tool calls are not part of it.
        """
        parts: List[str] = []
        for block in self.content:
            if isinstance(block, TextBlock):
                parts.append(block.text)
            elif isinstance(block, ToolResultBlock):
                parts.append(block.content)
        return "".join(parts)

    def with_text(self, text: str) -> "Message":
        """A copy whose Message.text is text, with its other blocks and fields kept.

        The first block that holds text keeps its place, a ToolResultBlock
        staying one, and any later one is dropped. A turn with no such block
        gains a TextBlock at its start.
        """
        blocks: List[Block] = []
        placed = False
        for block in self.content:
            if not isinstance(block, (TextBlock, ToolResultBlock)):
                blocks.append(block)
            elif not placed:
                placed = True
                blocks.append(
                    TextBlock(text)
                    if isinstance(block, TextBlock)
                    else replace(block, content=text)
                )
        if not placed:
            blocks.insert(0, TextBlock(text))
        return replace(self, content=tuple(blocks))

    @property
    def images(self) -> Tuple[bytes, ...]:
        """The bytes of the media blocks, for an adapter that has not moved to blocks.

        It goes when the adapters read blocks.

        Raises:
            ConfigurationError: When a media block is not an image: an adapter
                reading this could only drop it, so it is refused instead.
        """
        images: List[bytes] = []
        for block in self.content:
            if isinstance(block, MediaBlock):
                if not block.media_type.startswith("image/"):
                    raise ConfigurationError(
                        f"A message carries {bounded(block.media_type, 80)} media, "
                        "and this adapter delivers images only."
                    )
                images.append(block.data)
        return tuple(images)

    @property
    def tool_calls(self) -> Optional[Tuple[Mapping[str, Any], ...]]:
        """The tool call blocks as read-only mappings, for an adapter not on blocks yet.

        Each entry is {"id": str, "type": "function", "function": {"name": str,
        "arguments": mapping}}; None on a turn with no call. It goes when the
        adapters read blocks.
        """
        calls = tuple(
            MappingProxyType(
                {
                    "id": block.id,
                    "type": "function",
                    "function": MappingProxyType(
                        {"name": block.name, "arguments": block.arguments}
                    ),
                }
            )
            for block in self.content
            if isinstance(block, ToolCallBlock)
        )
        return calls or None

    def _result_block(self) -> Optional[ToolResultBlock]:
        for block in self.content:
            if isinstance(block, ToolResultBlock):
                return block
        return None

    @property
    def tool_call_id(self) -> Optional[str]:
        """The result block's tool_call_id, for an adapter not on blocks yet.

        None on a turn with no result block. It goes when the adapters read
        blocks.
        """
        result = self._result_block()
        return None if result is None else result.tool_call_id

    @property
    def name(self) -> Optional[str]:
        """The result block's tool name, for an adapter not on blocks yet.

        None on a turn with no result block. It goes when the adapters read
        blocks.
        """
        result = self._result_block()
        return None if result is None else result.name

    def __reduce__(self) -> Tuple[Any, ...]:
        # A read-only mapping cannot be pickled or deep-copied, so a message
        # reduces to its constructor arguments with metadata as a plain dict.
        return (
            type(self),
            (
                self.role,
                self.content,
                dict(self.metadata),
                self.importance,
                self.usage,
                self.provenance,
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dict; also the stable JSON shape for session storage.

        content is a list with one object per block, its "type" key naming the
        block: "text", "media" (data as base64 ASCII text), "thinking",
        "tool_call" (arguments with read-only mappings as dicts and tuples as
        lists) or "tool_result". metadata goes through plain_data, the
        dataclasses.asdict expansion that also reads the read-only metadata and
        writes an enum member as its value. provenance is its member's value, or
        None. from_dict reads this shape back.
        """
        return {
            "role": plain_data(self.role),
            "content": [_block_to_dict(block) for block in self.content],
            "metadata": plain_data(self.metadata),
            "importance": plain_data(self.importance),
            "usage": self.usage.to_dict() if self.usage is not None else None,
            "provenance": (
                self.provenance.value if self.provenance is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Message":
        """Rehydrate a Message from to_dict output; unknown keys are ignored and missing ones default.

        A message document older than blocks is not this shape: a string
        content and the retired keys tool_calls, name, tool_call_id and images
        are refused. SessionRecord.from_dict puts an older record's messages in
        this shape before it reads them.

        Raises:
            ConfigurationError: When data is not a Mapping or cannot be read,
                role is missing or not a str, content is missing or not a list
                of blocks to_dict wrote (see _block_from_dict), provenance names
                no Provenance member, or a retired key is present - the same
                type SessionRecord.from_dict and AgentCheckpoint.from_dict raise
                for a malformed persisted record, so one catch handles an
                unreadable session file.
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
        if type(entry["role"]) is not str:
            raise ConfigurationError(
                f"Message.from_dict: the message's role is "
                f"{type_name(entry['role'])}, not a str."
            )
        content = entry["content"]
        if not exact_isinstance(content, (list, tuple)):
            raise ConfigurationError(
                f"Message.from_dict: the message's content is {type_name(content)}, "
                "not a list of blocks."
            )
        for key in _RETIRED_MESSAGE_KEYS:
            if key in entry:
                raise ConfigurationError(
                    f"Message.from_dict: the message carries the retired key {key}; "
                    "its value belongs in a block."
                )
        # Usage is absent on caller-built messages; it rehydrates to None
        # rather than failing.
        raw_usage = entry.get("usage")
        return cls(
            role=cast(Role, entry["role"]),
            content=tuple(_block_from_dict(block) for block in content),
            metadata=entry.get("metadata", {}),
            importance=entry.get("importance", "normal"),
            usage=Usage.from_dict(raw_usage) if raw_usage is not None else None,
            provenance=_provenance_from_wire(entry.get("provenance")),
        )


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


def current_request_index(messages: Sequence[Message]) -> Optional[int]:
    """Return the index of the request of the turn in progress, or None.

    The request is the latest user message the conversation itself supplied.
    A user-role message the framework wrote (a tool observation, an agent
    correction, a compaction summary exchange, a re-grounded artifact) holds
    a Message.provenance and is never the request. A memory that bounds its
    history keeps this message verbatim, at its place in the returned history.
    """
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.role == "user" and message.provenance is None:
            return index
    return None


def coalesce_user_turns(messages: Sequence[Message]) -> List[Message]:
    """Join each run of adjacent user messages into one user message.

    The joined message holds one TextBlock, the text of each message joined by
    one blank line, then the media blocks of the run in order; its metadata is
    empty, its importance normal, and it has no other block and no usage. A run
    of one is returned as the same object, other roles and the order are
    untouched, and the input is never mutated. This works on the list sent to
    a model, never on memory, which keeps the separate messages. The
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
                    content=(
                        TextBlock("\n\n".join(message.text for message in run)),
                        *(
                            block
                            for message in run
                            for block in message.content
                            if isinstance(block, MediaBlock)
                        ),
                    ),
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


def _call_violation(call: ToolCallBlock) -> Optional[str]:
    """The first rule a tool call block breaks for a request, or None."""
    if type(call.id) is not str or not call.id:
        return "a tool_calls entry has no non-empty str id"
    if type(call.name) is not str or not call.name:
        return "a tool_calls entry's function has no non-empty str name"
    if not exact_isinstance(call.arguments, Mapping):
        return "a tool_calls entry's function arguments are not a mapping"
    return None


def tool_turn_violation(messages: Sequence[Message]) -> Optional[str]:
    """Return the first native tool-turn rule the messages break, or None.

    A ToolCallBlock on an assistant message has a non-empty str id, a non-empty
    str name and mapping arguments. A role "tool" message holds a ToolResultBlock
    whose tool_call_id is a non-empty str equal to the id of a call on the
    nearest preceding assistant message, with only role "tool" messages between
    them. The ids of one assistant message are distinct, and each is answered
    at most once. The text names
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
            for block in message.content:
                if not isinstance(block, ToolCallBlock):
                    continue
                violation = _call_violation(block)
                if violation is not None:
                    return f"message {index}: {violation}"
                call_id = exact_str(block.id)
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


def normalize_user_input(user_input: object) -> Tuple[Message, str]:
    """Return (user Message, request text) for what an agent's arun received.

    Only a role="user" Message or a non-empty str is accepted: an empty turn
    would give the model neither a request nor anything to continue from. A
    Message holding a provenance is refused, so user input never claims to be
    an observation, a correction, a summary or a re-grounded artifact.

    Raises:
        InvalidAgentInputError: When user_input is anything else.
    """
    if isinstance(user_input, Message):
        if user_input.role != "user":
            raise InvalidAgentInputError(
                f"The agent received a Message with role="
                f"{user_input.role!r}; the user-turn entry point "
                f"requires role='user'."
            )
        if user_input.provenance is not None:
            raise InvalidAgentInputError(
                "The agent received a user Message with provenance "
                f"{user_input.provenance.name}; provenance is written by the "
                "framework only."
            )
        content = user_input.text
        if not isinstance(content, str) or not content.strip():
            raise InvalidAgentInputError(
                "The agent received a user Message with empty "
                "content; a user turn requires non-empty text."
            )
        return user_input, content
    if not isinstance(user_input, str):
        raise InvalidAgentInputError(
            "A user turn is a non-empty str or a user Message; the agent "
            f"received {type_name(user_input)}."
        )
    if not user_input.strip():
        raise InvalidAgentInputError(
            "The agent received empty user input; a user turn requires non-empty text."
        )
    return Message.user(user_input), user_input
