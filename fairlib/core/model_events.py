# <NOT_REVIEWED>
# fairlib/core/model_events.py
"""The values that cross between ChatModel and an AbstractModelAdapter.

ChatModel hands an adapter a ModelRequest, the adapter's prepare returns a
PreparedRequest, and its generate yields ModelEvent values. Each one defined here
is frozen and checks its own shape when it is built, so a malformed value is
refused typed where the adapter made it.
"""

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Optional, Tuple, Union

from fairlib.core.errors import ConfigurationError
from fairlib.core.events import FairlibEvent
from fairlib.core.json_utils import plain_data
from fairlib.core.limits import exact_isinstance, exception_text, type_name
from fairlib.core.message import ROLE_VOCABULARY, Message, Role, Usage
from fairlib.core.persistence import read_only_containers


def _check_text(owner: str, name: str, value: object) -> None:
    """Refuse a field that is not text."""
    if not exact_isinstance(value, str):
        raise ConfigurationError(f"{owner}.{name} is {type_name(value)}; expected str.")


@dataclass(frozen=True)
class ToolSpec:
    """One tool a native tool call may name.

    input_schema is the tool's JSON Schema, as input_json_schema writes it. It is
    copied when the spec is built and held read-only, each mapping as a read-only
    mapping and each list as a tuple; plain_data gives a provider's JSON writer
    its plain copy.
    """

    name: str
    description: str
    input_schema: Mapping[str, Any]

    def __post_init__(self) -> None:
        _check_text("ToolSpec", "name", self.name)
        _check_text("ToolSpec", "description", self.description)
        schema = self.input_schema
        if not exact_isinstance(schema, Mapping):
            raise ConfigurationError(
                "ToolSpec.input_schema is a JSON Schema mapping; got "
                f"{type_name(schema)}."
            )
        try:
            copied = dict(schema)
        except Exception as exc:  # noqa: BLE001 - a mapping subclass is caller code
            raise ConfigurationError(
                f"ToolSpec.input_schema could not be read: {exception_text(exc)}"
            ) from exc
        object.__setattr__(
            self,
            "input_schema",
            read_only_containers(plain_data(copied), what="ToolSpec.input_schema"),
        )


@dataclass(frozen=True)
class ModelRequest:
    """One call to a model, as ChatModel hands it to an adapter's prepare.

    Every field is already settled, so prepare reads it and checks nothing.
    messages are the call's messages with every declared control-token text made
    inert, and a message with nothing to make inert is the object the caller
    passed. tools are what a native tool call may name. options are the options
    the model was built with merged with the run's and the call's, read-only:
    later wins per name, stop sequences add up in one list, and a declared synonym
    arrives under the neutral name it spells, which prepare maps onto its
    provider's field. capture is whether the rendered request is wanted: an
    adapter that renders its prompt keeps it in the payload, so generate can yield
    RenderedPrompt. response_schema is the JSON Schema the call constrains its
    reply to, under any spelling, as the caller passed it, or None; it is never in
    options. request_digest is the digest of the caller's messages, the value the
    call's own events carry, and an adapter copies it onto an event it yields.
    """

    messages: Tuple[Message, ...]
    tools: Tuple[ToolSpec, ...] = ()
    options: Mapping[str, Any] = field(default_factory=dict)
    capture: bool = False
    response_schema: Optional[Mapping[str, Any]] = None
    request_digest: str = ""

    def __post_init__(self) -> None:
        _check_text("ModelRequest", "request_digest", self.request_digest)
        if not exact_isinstance(self.messages, (list, tuple)):
            raise ConfigurationError(
                f"ModelRequest.messages is {type_name(self.messages)}; expected a "
                "list or tuple of messages."
            )
        if not exact_isinstance(self.tools, (list, tuple)):
            raise ConfigurationError(
                f"ModelRequest.tools is {type_name(self.tools)}; expected a list or "
                "tuple of ToolSpec."
            )
        for tool in self.tools:
            if not exact_isinstance(tool, ToolSpec):
                raise ConfigurationError(
                    f"A ModelRequest tool is {type_name(tool)}; expected a ToolSpec."
                )
        if not exact_isinstance(self.options, Mapping):
            raise ConfigurationError(
                f"ModelRequest.options is {type_name(self.options)}; expected a mapping."
            )
        if type(self.capture) is not bool:
            raise ConfigurationError(
                f"ModelRequest.capture is {type_name(self.capture)}; expected a bool."
            )
        if self.response_schema is not None and not exact_isinstance(
            self.response_schema, Mapping
        ):
            raise ConfigurationError(
                f"ModelRequest.response_schema is {type_name(self.response_schema)}; "
                "expected a mapping or None."
            )
        object.__setattr__(self, "messages", tuple(self.messages))
        object.__setattr__(self, "tools", tuple(self.tools))
        object.__setattr__(self, "options", MappingProxyType(dict(self.options)))


@dataclass(frozen=True)
class PreparedRequest:
    """What an adapter's prepare returns: the payload and its role order.

    payload is whatever the adapter's generate takes, and it holds no credential,
    since capture publishes it. roles are the roles the provider receives, in
    fairlib's vocabulary: a provider's own name for a role is mapped back, a
    system instruction sent outside the message list counts as one leading
    system, and a message folded into another is left out.
    """

    payload: object
    roles: Tuple[Role, ...]

    def __post_init__(self) -> None:
        if not exact_isinstance(self.roles, (list, tuple)):
            raise ConfigurationError(
                f"PreparedRequest.roles is {type_name(self.roles)}; expected a list "
                "or tuple of role names."
            )
        roles = tuple(self.roles)
        for role in roles:
            if not exact_isinstance(role, str) or role not in ROLE_VOCABULARY:
                raise ConfigurationError(
                    "PreparedRequest.roles holds something outside fairlib's Role "
                    f"vocabulary: a {type_name(role)}."
                )
        object.__setattr__(self, "roles", roles)


@dataclass(frozen=True)
class TextDelta:
    """A piece of the reply's text, in order."""

    text: str

    def __post_init__(self) -> None:
        _check_text("TextDelta", "text", self.text)


@dataclass(frozen=True)
class ThinkingDelta:
    """A piece of the model's reasoning, in order; it is never part of the reply's text."""

    text: str

    def __post_init__(self) -> None:
        _check_text("ThinkingDelta", "text", self.text)


@dataclass(frozen=True)
class ToolCallDelta:
    """A piece of one native tool call: its id, and its arguments as JSON text so far.

    name is the tool's name on any piece of the call that states it, and None
    on the others. The pieces of one call_id join, in order, to a JSON object.
    """

    call_id: str
    name: Optional[str]
    arguments_json_fragment: str

    def __post_init__(self) -> None:
        _check_text("ToolCallDelta", "call_id", self.call_id)
        if self.name is not None:
            _check_text("ToolCallDelta", "name", self.name)
        _check_text(
            "ToolCallDelta", "arguments_json_fragment", self.arguments_json_fragment
        )


@dataclass(frozen=True)
class UsageDelta:
    """The provider's usage so far, yielded when a token count changes before the end.

    usage is the running total, never an increment, so a later UsageDelta replaces
    an earlier one: a count that was an int stays an int and never decreases, and
    the finish's usage is no smaller. It holds at least one token count and names
    no done reason, which belongs to the finish.
    """

    usage: Usage

    def __post_init__(self) -> None:
        usage = self.usage
        if not exact_isinstance(usage, Usage):
            raise ConfigurationError(
                f"UsageDelta.usage is {type_name(usage)}; expected a Usage."
            )
        if usage.prompt_tokens is None and usage.completion_tokens is None:
            raise ConfigurationError("UsageDelta.usage holds no token count.")
        if usage.done_reason is not None or usage.raw_done_reason is not None:
            raise ConfigurationError(
                "UsageDelta.usage names a done reason, which belongs to the "
                "ModelFinished."
            )


@dataclass(frozen=True)
class RenderedPrompt:
    """The exact text the model reads, yielded first and only under capture."""

    text: str

    def __post_init__(self) -> None:
        _check_text("RenderedPrompt", "text", self.text)


@dataclass(frozen=True)
class ModelFinished:
    """The end of a reply: the assistant message, and the provider's usage if any.

    A message holding no text takes the joined TextDelta pieces, one holding no
    thinking the joined ThinkingDelta pieces, and one holding no tool call the
    joined ToolCallDelta pieces, so an adapter need not join them itself. usage,
    when given, is the reply's usage whatever the message carries. With no usage
    here or on the message, the last UsageDelta is the reply's usage.
    """

    message: Message
    usage: Optional[Usage] = None

    def __post_init__(self) -> None:
        if not exact_isinstance(self.message, Message):
            raise ConfigurationError(
                f"ModelFinished.message is {type_name(self.message)}; expected a "
                "Message."
            )
        if self.message.role != "assistant":
            raise ConfigurationError(
                "ModelFinished.message is the assistant's reply; its role is "
                f"{self.message.role!r}."
            )
        if self.usage is not None and not exact_isinstance(self.usage, Usage):
            raise ConfigurationError(
                f"ModelFinished.usage is {type_name(self.usage)}; expected a Usage "
                "or None."
            )


ModelEvent = Union[
    TextDelta,
    ThinkingDelta,
    ToolCallDelta,
    UsageDelta,
    RenderedPrompt,
    ModelFinished,
    FairlibEvent,
]
"""What an adapter's generate yields; a FairlibEvent is for ChatModel to publish."""
