# <NOT_REVIEWED>
"""The model adapter for Anthropic's Claude models.

It turns a ModelRequest into the arguments of one Messages API call and makes that
call on the async client. ChatModel, which drives it, does the rest.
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
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    cast,
)

if TYPE_CHECKING:
    from anthropic import AsyncAnthropic

    ANTHROPIC_INSTALLED = True
else:
    try:
        from anthropic import AsyncAnthropic

        ANTHROPIC_INSTALLED = True
    except ImportError:
        ANTHROPIC_INSTALLED = False

from fairlib.core.errors import AdapterError, DegradedResponse
from fairlib.core.interfaces.model_adapter import AbstractModelAdapter
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exception_type_name,
)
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
from fairlib.modules.mal.resilience import Resilience, log_breaker_change, retyped
from fairlib.modules.mal.schema_dialects import (
    ANTHROPIC,
    RAW_OUTPUT_CHARS,
    prepared_schema,
    schema_refusal,
)
from fairlib.modules.mal.usage_mapping import (
    finished_usage,
    stream_partial_usage,
    usage_from_anthropic_response,
)

logger = get_logger(__name__)


def _snapshot_usage(stream: Any) -> Optional[Usage]:
    """The usage of a stream's message snapshot, or None when it cannot be read.

    It is read only after a text delta, so message_start has been seen and
    the SDK's snapshot exists; anything the read raises reads as no usage,
    and is logged at debug by its type alone (the SDK's text is not).
    """
    try:
        snapshot = stream.current_message_snapshot
    except Exception as exc:  # noqa: BLE001 - a partial is best-effort accounting
        logger.debug(
            "the stream's usage snapshot could not be read: %s",
            exception_type_name(exc),
        )
        return None
    return usage_from_anthropic_response(snapshot)


# anthropic SDK >=1.x dropped temperature/top_p/top_k as typed kwargs on
# messages.create/stream; the Messages API still accepts them in the JSON
# body. Route through extra_body so chat()/grading callers keep working.
_SAMPLING_KWARGS = ("temperature", "top_k", "top_p")


def _degraded(exc: Exception) -> DegradedResponse:
    """The typed failure of a raw one; the API words an overflow on a plain 400."""
    failure = DegradedResponse.classify(exc, provider="anthropic")
    if "prompt is too long" in (failure.raw_output or "").lower():
        return retyped(failure, DegradedResponse.Kind.CONTEXT_LENGTH)
    return failure


def _text_of_content(content: object) -> Optional[str]:
    """Join every text block; None when the reply has none (thinking/tool-only)."""
    if not content:
        return None
    texts = [
        block.text
        for block in content  # type: ignore[attr-defined]
        if getattr(block, "type", None) == "text"
        and exact_isinstance(getattr(block, "text", None), str)
    ]
    return "".join(texts) if texts else None


def _reply_of(response: Any) -> Message:
    """The assistant Message of one Messages API response.

    Claude 5 may lead with a thinking block, so text blocks only are read;
    an empty, thinking-only or tool_use-only response is malformed for chat.

    Raises:
        DegradedResponse: MALFORMED_RESPONSE when there is no text block,
            carrying the response's usage, since the provider billed it.
    """
    usage = usage_from_anthropic_response(response)
    text = _text_of_content(response.content)
    if text is None:
        stop_reason = getattr(response, "stop_reason", None)
        message = "Anthropic returned a response with no text content block."
        if stop_reason is not None:
            message = f"{message} stop_reason={stop_reason!r}."
        raise DegradedResponse.for_kind(
            DegradedResponse.Kind.MALFORMED_RESPONSE,
            message,
            provider="anthropic",
            raw_output=bounded(
                f"{response.content!s} (stop_reason={stop_reason!r})",
                RAW_OUTPUT_CHARS,
            ),
            usage=usage,
        )
    return Message.assistant(text, usage=finished_usage(usage))


class AnthropicAdapter(AbstractModelAdapter):
    """Adapter for Anthropic Claude models via the official anthropic library.

    Pass it to ChatModel: ChatModel(AnthropicAdapter()). The leading run of system
    messages is the top-level system parameter the Messages API requires, joined by
    a blank line; every other message is sent in order. It declares no tool_results,
    so ChatModel refuses a role "tool" message and an assistant message carrying
    tool_calls. A call's response_schema is sent as output_config.format, a
    json_schema in the anthropic dialect (fairlib.modules.mal.schema_dialects).
    """

    # The API's own stop name, which spells the neutral stop.
    provider_option_names = frozenset({"stop_sequences"})
    provider_option_aliases = MappingProxyType({"stop_sequences": "stop"})

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "claude-opus-4-8",
        timeout: Optional[float] = None,
    ):
        """
        Args:
            api_key: Anthropic API key; read from ANTHROPIC_API_KEY when
                omitted.
            model_name: Anthropic model to call.
            timeout: Wall-clock deadline in seconds per call; None means
                no deadline.

        Raises:
            MissingExtraError: If anthropic is not installed (the anthropic
                extra).
            AdapterError: If no API key is available.
            ConfigurationError: If timeout is zero, negative, NaN, or
                non-numeric.
        """
        if not ANTHROPIC_INSTALLED:
            from fairlib.core.optional_deps import missing_extra_error

            missing_extra_error(
                extra="anthropic", purpose="AnthropicAdapter", package="anthropic"
            )

        resolved_api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not resolved_api_key:
            raise AdapterError(
                "Anthropic API key not found. Please provide it directly or set the ANTHROPIC_API_KEY environment variable.",
                provider="anthropic",
            )

        self._resilience = Resilience(
            provider="anthropic", timeout=timeout, emit=log_breaker_change
        )
        self.timeout = self._resilience.timeout
        # The SDK-native timeout is what cancels a hung request (the SDK
        # default is 600s); the Resilience deadline sits on top of it.
        self._clients = ClientPerLoop(
            partial(AsyncAnthropic, api_key=resolved_api_key, timeout=self.timeout)
        )
        self.model_name = model_name

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter=type(self).__name__,
            model_name=self.model_name,
            provider="anthropic",
            adapter_kwargs={},
        )

    def network_egress(self) -> Sequence[Tuple[str, int]]:
        return (("api.anthropic.com", 443),)

    def estimate_token_count(self, text: str) -> int:
        return len(text) // 4

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        """Why structured outputs cannot constrain a reply to schema (the anthropic dialect)."""
        return schema_refusal(schema, ANTHROPIC)

    def prepare(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
        """The Messages API call's arguments, and whether generate streams it.

        The system messages are the leading run, so they are the system parameter
        and nothing is moved. Stop goes under the API's own name, and max_tokens,
        which the API requires, defaults to 2048.
        """
        system_parts: List[str] = []
        messages: List[Dict[str, Any]] = []
        for message in request.messages:
            if message.role == "system":
                system_parts.append(message.text)
            else:
                messages.append({"role": message.role, "content": message.text})
        system = "\n\n".join(system_parts)
        options = dict(request.options)
        arguments: Dict[str, Any] = {
            "model": self.model_name,
            "system": system,
            "messages": messages,
            "max_tokens": options.pop("max_tokens", 2048),
        }
        if "stop" in options:
            options["stop_sequences"] = options.pop("stop")
        sampling = {key: options.pop(key) for key in _SAMPLING_KWARGS if key in options}
        if sampling:
            arguments["extra_body"] = sampling
        arguments.update(options)
        if request.response_schema is not None:
            arguments["output_config"] = {
                "format": {
                    "type": "json_schema",
                    "schema": prepared_schema(
                        request.response_schema, ANTHROPIC
                    ).schema,
                }
            }
        roles: List[Role] = ["system"] if system else []
        roles.extend(cast(Role, entry["role"]) for entry in messages)
        return PreparedRequest({"request": arguments, "stream": stream}, tuple(roles))

    async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
        """Make the one call the payload states.

        A call that does not stream yields no UsageDelta: its one response holds
        the usage, on its finish or on its failure.

        Raises:
            DegradedResponse: When the Anthropic client raises, the original
                exception chained, or MALFORMED_RESPONSE, carrying the response's
                usage, when a whole reply holds no text block.
        """
        prepared = cast(Dict[str, Any], payload)
        arguments: Dict[str, Any] = prepared["request"]
        if prepared["stream"]:
            async with aclosing(
                self._resilience.stream_async(lambda: self._stream(arguments))
            ) as events:
                async for event in events:
                    yield event
            return
        reply = await self._resilience.invoke_async(lambda: self._reply(arguments))
        if reply.text:
            yield TextDelta(reply.text)
        yield ModelFinished(reply)

    async def _reply(self, arguments: Dict[str, Any]) -> Message:
        client = self._clients.current()
        try:
            response = await client.messages.create(**arguments)
        except Exception as e:
            raise _degraded(e) from e
        return _reply_of(response)

    async def _stream(
        self, arguments: Dict[str, Any]
    ) -> AsyncGenerator[ModelEvent, None]:
        """The events of one stream; the usage counted so far follows a text delta."""
        client = self._clients.current()
        try:
            async with client.messages.stream(**arguments) as stream:
                counted_so_far: Optional[Usage] = None
                async for text in stream.text_stream:
                    yield TextDelta(text)
                    counted = stream_partial_usage(
                        _snapshot_usage(stream), counted_so_far
                    )
                    if counted is not None:
                        counted_so_far = counted
                        yield UsageDelta(counted)
                final = await stream.get_final_message()
        except Exception as e:
            raise _degraded(e) from e
        yield ModelFinished(
            Message.assistant(""), finished_usage(usage_from_anthropic_response(final))
        )

    def control_token_texts(self) -> frozenset[str]:
        """An empty set: the wire carries each role as structure, never as text.

        Anthropic's Messages API sends each role as a structured field, so no message text
        can spell a turn marker.
        """
        return frozenset()

    def get_model_capabilities(self) -> ModelCapabilities:
        """Describe the model's known capabilities.

        guaranteed_concurrent_calls is 1000, the connection pool of each
        anthropic SDK client the adapter builds.
        """
        return ModelCapabilities(
            streaming=True,
            tool_calling=False,
            vision=False,
            input_media=frozenset(),
            max_context_window=200000,
            # The Messages API has no seed or penalty fields; stop is
            # carried under the API's own name, stop_sequences.
            generation_options=frozenset(
                {
                    "max_tokens",
                    "response_schema",
                    "stop",
                    "temperature",
                    "top_k",
                    "top_p",
                }
            ),
            tool_results=False,
            # The Messages API states no stop-sequence limit.
            max_stop_sequences=None,
            # The anthropic SDK client's connection pool holds 1000 connections.
            guaranteed_concurrent_calls=1000,
        )
