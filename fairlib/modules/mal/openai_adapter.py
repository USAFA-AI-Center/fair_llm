# <NOT_REVIEWED>
# fairlib.modules.mal/openai_adapter.py
"""The model adapter for OpenAI's chat completion models.

It turns a ModelRequest into the arguments of one chat completion call and makes
that call on the async client. ChatModel, which drives it, does the rest.
"""

import os
from contextlib import aclosing
from functools import partial
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    cast,
)

if TYPE_CHECKING:
    from openai import AsyncOpenAI

    OPENAI_INSTALLED = True
else:
    try:
        from openai import AsyncOpenAI

        OPENAI_INSTALLED = True
    except ImportError:
        AsyncOpenAI = None
        OPENAI_INSTALLED = False

from fairlib.core.errors import AdapterError, DegradedResponse
from fairlib.core.events import FairlibEvent
from fairlib.core.interfaces.model_adapter import AbstractModelAdapter
from fairlib.core.limits import exact_isinstance, exact_str
from fairlib.core.log import get_logger
from fairlib.core.message import Message, Role, Usage
from fairlib.core.model_events import (
    ModelEvent,
    ModelFinished,
    ModelRequest,
    PreparedRequest,
    TextDelta,
    UsageDelta,
)
from fairlib.core.types import ModelCapabilities, ModelDescription
from fairlib.modules.mal.client_per_loop import ClientPerLoop
from fairlib.modules.mal.resilience import Resilience, log_breaker_change
from fairlib.modules.mal.schema_dialects import (
    OPENAI_STRICT,
    PreparedSchema,
    prepared_schema,
    refused_reply,
    reply_without_added_nulls,
    schema_refusal,
    strict_response_format,
)
from fairlib.modules.mal.usage_mapping import (
    OpenAIStreamTally,
    finished_usage,
    stream_partial_usage,
    usage_from_openai_response,
)

logger = get_logger(__name__)

# Marks a field the SDK object does not carry at all.
_ABSENT = object()


def _unreadable(
    usage: Optional[Usage], what: str
) -> Tuple[Message, Optional[DegradedResponse]]:
    """The empty reply and the MALFORMED_RESPONSE failure, carrying usage, for a reply with what."""
    return Message.assistant("", usage=usage), (
        DegradedResponse.for_kind(
            DegradedResponse.Kind.MALFORMED_RESPONSE,
            f"openai: the reply carries {what}",
            provider="openai",
            usage=usage,
        )
    )


def _reply_message(
    response: Any,
    prepared: Optional[PreparedSchema],
    emit: Callable[[FairlibEvent], None],
) -> Tuple[Message, Optional[DegradedResponse]]:
    """The reply as a Message, and the failure to raise when the model refused the call.

    A reply with a refusal (refused_reply), with no choice, or whose first
    choice carries no message field or a message with no content field
    (the SDK keeps a body's non-object choice or message as it came) is
    that failure, carrying the reply's usage; a message of None and
    content that is not text are read as the empty text.
    """
    usage = usage_from_openai_response(response)
    choices = getattr(response, "choices", None)
    # Length and the first item are read through the base list, so a list
    # subclass cannot lie about either.
    if not exact_isinstance(choices, list) or list.__len__(choices) == 0:
        return _unreadable(usage, "no choice")
    response_message = getattr(list.__getitem__(choices, 0), "message", _ABSENT)
    if response_message is None:
        return Message.assistant("", usage=finished_usage(usage)), None
    content = getattr(response_message, "content", _ABSENT)
    if response_message is _ABSENT or content is _ABSENT:
        return _unreadable(usage, "a choice the adapter cannot read")
    refused = refused_reply(
        getattr(response_message, "refusal", None), "openai", usage=usage
    )
    text = exact_str(content) if exact_isinstance(content, str) else ""
    reply = Message.assistant(
        reply_without_added_nulls(text, prepared, "openai", emit),
        usage=finished_usage(usage),
    )
    return reply, refused


class OpenAIAdapter(AbstractModelAdapter):
    """Adapter for OpenAI chat models via the official openai library.

    Pass it to ChatModel: ChatModel(OpenAIAdapter(model_name="gpt-4o")). It declares
    neither tool_calling nor tool_results: it sends no tool definitions, and
    ChatModel refuses a role "tool" message and an assistant message carrying
    tool_calls. A call's response_schema is sent as a strict json_schema
    response_format in the openai_strict dialect
    (fairlib.modules.mal.schema_dialects); the nulls strict mode makes the model
    write for unset optional fields are removed from the reply, and a stream
    carrying such a schema yields its text as one piece, once they are removed.
    """

    # The API's own output-budget name, which max_tokens aliases onto.
    provider_option_names = frozenset({"max_completion_tokens"})
    provider_option_aliases = MappingProxyType({"max_completion_tokens": "max_tokens"})

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gpt-4o",
        timeout: Optional[float] = None,
    ):
        """
        Args:
            api_key: OpenAI API key; read from OPENAI_API_KEY when omitted.
            model_name: OpenAI model to call.
            timeout: Wall-clock deadline in seconds per call; None means
                no deadline.

        Raises:
            MissingExtraError: If openai is not installed (the openai extra).
            AdapterError: If no API key is available.
            ConfigurationError: If timeout is zero, negative, NaN, or
                non-numeric.
        """
        if not OPENAI_INSTALLED:
            from fairlib.core.optional_deps import missing_extra_error

            missing_extra_error(
                extra="openai", purpose="OpenAIAdapter", package="openai"
            )

        resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not resolved_api_key:
            raise AdapterError(
                "OpenAI API key not found. Please provide it directly or set the OPENAI_API_KEY environment variable.",
                provider="openai",
            )

        self._resilience = Resilience(
            provider="openai", timeout=timeout, emit=log_breaker_change
        )
        self.timeout = self._resilience.timeout
        # The SDK-native timeout is what cancels a hung request (the SDK
        # default is 600s); the Resilience deadline sits on top of it.
        self._clients = ClientPerLoop(
            partial(AsyncOpenAI, api_key=resolved_api_key, timeout=self.timeout)
        )
        self.model_name = model_name

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter=type(self).__name__,
            model_name=self.model_name,
            provider="openai",
            adapter_kwargs={},
        )

    def network_egress(self) -> Sequence[Tuple[str, int]]:
        return (("api.openai.com", 443),)

    def estimate_token_count(self, text: str) -> int:
        return len(text) // 4

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        """Why strict mode cannot constrain a reply to schema (the openai_strict dialect)."""
        return schema_refusal(schema, OPENAI_STRICT)

    def prepare(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
        """The chat completion's arguments, and what generate needs to read its reply.

        request holds the arguments of the SDK call. strict_schema is the prepared
        schema reply reading removes the added nulls by, and stream says which of
        the two calls generate makes.
        """
        messages: List[Dict[str, Any]] = []
        for message in request.messages:
            entry: Dict[str, Any] = {"role": message.role, "content": message.text}
            if message.name:
                entry["name"] = message.name
            messages.append(entry)
        arguments: Dict[str, Any] = {"model": self.model_name, "messages": messages}
        arguments.update(request.options)
        if "max_tokens" in arguments:
            arguments["max_completion_tokens"] = arguments.pop("max_tokens")
        strict_schema: Optional[PreparedSchema] = None
        if request.response_schema is not None:
            strict_schema = prepared_schema(request.response_schema, OPENAI_STRICT)
            arguments["response_format"] = strict_response_format(strict_schema)
        if stream:
            arguments["stream"] = True
            arguments["stream_options"] = {"include_usage": True}
        payload = {
            "request": arguments,
            "strict_schema": strict_schema,
            "stream": stream,
        }
        return PreparedRequest(
            payload, tuple(cast(Role, entry["role"]) for entry in messages)
        )

    async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
        """Make the one call the payload states.

        A call that does not stream yields no UsageDelta: its one response holds
        the usage, on its finish or on its failure.

        Raises:
            DegradedResponse: When the OpenAI client raises, the original exception
                chained. MALFORMED_RESPONSE, carrying the reply's usage, when the
                reply is the model's refusal or carries no choice.
        """
        prepared = cast(Dict[str, Any], payload)
        if prepared["stream"]:
            async with aclosing(
                self._resilience.stream_async(lambda: self._stream(prepared))
            ) as events:
                async for event in events:
                    yield event
            return
        reply, published = await self._resilience.invoke_async(
            lambda: self._reply(prepared)
        )
        if reply.text:
            yield TextDelta(reply.text)
        for event in published:
            yield event
        yield ModelFinished(reply)

    async def _reply(
        self, prepared: Dict[str, Any]
    ) -> Tuple[Message, List[FairlibEvent]]:
        """One whole reply, and the events its reading gave to publish."""
        published: List[FairlibEvent] = []
        client = self._clients.current()
        try:
            response = await client.chat.completions.create(**prepared["request"])
            reply, refused = _reply_message(
                response, prepared["strict_schema"], published.append
            )
        except Exception as e:
            raise DegradedResponse.classify(e, provider="openai") from e
        if refused is not None:
            raise refused
        return reply, published

    async def _stream(
        self, prepared: Dict[str, Any]
    ) -> AsyncGenerator[ModelEvent, None]:
        """The events of one stream; text is held when a schema may add nulls."""
        strict_schema: Optional[PreparedSchema] = prepared["strict_schema"]
        held = strict_schema is not None and strict_schema.adds_nulls
        tally = OpenAIStreamTally()
        parts: List[str] = []
        counted_so_far: Optional[Usage] = None
        client = self._clients.current()
        try:
            stream = await client.chat.completions.create(**prepared["request"])
            async for chunk in stream:
                text = tally.text(chunk)
                if text and held:
                    parts.append(text)
                elif text:
                    yield TextDelta(text)
                counted = stream_partial_usage(tally.usage(), counted_so_far)
                if counted is not None:
                    counted_so_far = counted
                    yield UsageDelta(counted)
        except Exception as e:
            raise DegradedResponse.classify(e, provider="openai") from e
        refused = refused_reply(tally.refusal(), "openai", usage=tally.usage())
        if refused is not None:
            raise refused
        if parts:
            published: List[FairlibEvent] = []
            whole = reply_without_added_nulls(
                "".join(parts), strict_schema, "openai", published.append
            )
            if whole:
                yield TextDelta(whole)
            for event in published:
                yield event
        yield ModelFinished(Message.assistant(""), finished_usage(tally.usage()))

    def control_token_texts(self) -> frozenset[str]:
        """An empty set: the wire carries each role as structure, never as text.

        OpenAI's chat API sends each role as a structured field, so no message text
        can spell a turn marker.
        """
        return frozenset()

    def get_model_capabilities(self) -> ModelCapabilities:
        """Describe the model's known capabilities.

        guaranteed_concurrent_calls is 1000, the connection pool of each
        openai SDK client the adapter builds.
        """
        return ModelCapabilities(
            streaming=True,
            tool_calling=False,
            vision=False,
            input_media=frozenset(),
            max_context_window=128000,
            # top_k is not a Chat Completions parameter; the rest are.
            generation_options=frozenset(
                {
                    "frequency_penalty",
                    "max_tokens",
                    "presence_penalty",
                    "response_schema",
                    "seed",
                    "stop",
                    "temperature",
                    "top_p",
                }
            ),
            # No fairlib producer sends a paired tool turn to this adapter,
            # and none is proven live, so native tool results are refused.
            tool_results=False,
            # The chat completions API takes up to 4 stop sequences.
            max_stop_sequences=4,
            # The openai SDK client's connection pool holds 1000 connections.
            guaranteed_concurrent_calls=1000,
        )
