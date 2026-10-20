# <NOT_REVIEWED>
"""Anthropic Claude adapter implementing AbstractChatModel."""

import os
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Tuple,
    cast,
)

if TYPE_CHECKING:
    import anthropic
    from anthropic import Anthropic, AsyncAnthropic
    from anthropic.types import MessageParam

    ANTHROPIC_INSTALLED = True
else:
    try:
        import anthropic
        from anthropic import Anthropic, AsyncAnthropic

        ANTHROPIC_INSTALLED = True
    except ImportError:
        ANTHROPIC_INSTALLED = False

from fairlib.core.errors import AdapterError, DegradedResponse
from fairlib.core.interfaces.llm import (
    AbstractChatModel,
    ModelCapabilities,
    ModelDescription,
)
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exception_type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.message import Message, Role, Usage
from fairlib.modules.mal.resilience import Resilience
from fairlib.modules.mal.schema_dialects import (
    ANTHROPIC,
    RAW_OUTPUT_CHARS,
    prepared_schema,
    schema_refusal,
)
from fairlib.modules.mal.usage_mapping import (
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
_SAMPLING_KWARGS = frozenset({"temperature", "top_p", "top_k"})


def _stop_carried(options: Dict[str, Any]) -> Dict[str, Any]:
    """Carry the neutral stop name under the API's own spelling, stop_sequences.

    The option rule refuses a mapping that names both, so at most one is
    present; each layer (construction options, call options) is carried
    before the merge, so a call's stop under either spelling adds to a
    construction stop under either spelling.
    """
    out = dict(options)
    if "stop" in out:
        out["stop_sequences"] = out.pop("stop")
    stop = out.get("stop_sequences")
    if type(stop) is str:
        # The API takes a list; a single stop string is its one entry.
        out["stop_sequences"] = [stop]
    return out


def _sdk_request_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Move sampling params into extra_body for anthropic SDK 1.x+."""
    out = dict(kwargs)
    extra = dict(out.pop("extra_body", None) or {})
    for key in _SAMPLING_KWARGS:
        if key in out:
            extra[key] = out.pop(key)
    if extra:
        out["extra_body"] = extra
    return out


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
    return Message(role="assistant", content=text, usage=usage)


def _payload_roles(
    system_prompt: str, anthropic_messages: List["MessageParam"]
) -> List[Role]:
    """The roles the API receives, in fairlib's vocabulary.

    The system prompt travels outside the message list and counts as one
    leading system turn.
    """
    roles: List[Role] = ["system"] if system_prompt else []
    for entry in anthropic_messages:
        # The API's own name, read as sent; _emit_request refuses one
        # outside the Role vocabulary at run time.
        roles.append(cast(Role, str(entry.get("role"))))
    return roles


class AnthropicAdapter(AbstractChatModel):
    """Adapter for Anthropic Claude models via the official anthropic library.

    The leading run of system messages is the top-level system parameter
    the Messages API requires, joined by a blank line; every other message
    is sent in order. A system message after a non-system message, a role
    "tool" message and an assistant message carrying tool_calls are refused
    (AbstractChatModel._checked_messages): the adapter declares no
    tool_results. A call's response_schema is sent as output_config.format,
    a json_schema in the anthropic dialect
    (fairlib.modules.mal.schema_dialects).
    """

    # The API's own stop name, which spells the neutral stop.
    provider_option_names = frozenset({"stop_sequences"})
    provider_option_aliases = MappingProxyType({"stop_sequences": "stop"})

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "claude-opus-4-8",
        timeout: Optional[float] = None,
        options: Optional[Dict[str, Any]] = None,
    ):
        """
        Args:
            api_key: Anthropic API key; read from ANTHROPIC_API_KEY when
                omitted.
            model_name: Anthropic model to call.
            timeout: Wall-clock deadline in seconds per call; None means
                no deadline.
            options: Generation options applied to every call; call options
                override these defaults.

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
            provider="anthropic", timeout=timeout, emit=self._emit_event
        )
        self.timeout = self._resilience.timeout
        # The SDK-native timeout is what cancels a hung request (the SDK
        # default is 600s); the async Resilience deadline sits on top of it.
        self.sync_client = Anthropic(api_key=resolved_api_key, timeout=self.timeout)
        self.async_client = AsyncAnthropic(
            api_key=resolved_api_key, timeout=self.timeout
        )
        self.model_name = model_name
        self.options = self._checked_persisted_options(options or {})

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter=type(self).__name__,
            model_name=self.model_name,
            provider="anthropic",
            adapter_kwargs={"options": dict(self.options)},
        )

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        """Why structured outputs cannot constrain a reply to schema (the anthropic dialect)."""
        return schema_refusal(schema, ANTHROPIC)

    def _request_options(
        self, kwargs: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
        """The construction options under the call's checked options, and the call's schema.

        Each layer carries stop under the API's name before the merge, so a
        call option outranks a construction option under either spelling,
        and a call's stop sequences add to the construction ones
        (_merged_option_layers). A call's response_schema is returned beside
        the options, as passed; _sdk_kwargs sends it.
        """
        call = self._checked_call_options(kwargs)
        schema = self._call_response_schema(call)
        options = self._merged_option_layers(
            _stop_carried(self.options),
            _stop_carried(call),
            stop_name="stop_sequences",
        )
        return options, schema

    @staticmethod
    def _sdk_kwargs(
        kwargs: Dict[str, Any], schema: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """The SDK's keyword arguments, with the schema as output_config.format."""
        sdk_kwargs = _sdk_request_kwargs(kwargs)
        if schema is not None:
            sdk_kwargs["output_config"] = {
                "format": {
                    "type": "json_schema",
                    "schema": prepared_schema(schema, ANTHROPIC).schema,
                }
            }
        return sdk_kwargs

    def _prepare_messages(
        self, messages: List[Message]
    ) -> Tuple[str, List["MessageParam"]]:
        """
        Split messages into the system prompt and the Anthropic messages list.

        Returns:
            A tuple of the system prompt string and the message dicts.
        """
        self._checked_messages(messages)
        self._refuse_images_without_vision(messages)
        system_parts: List[str] = []
        anthropic_messages: List["MessageParam"] = []
        for msg in messages:
            # The role check guarantees the system messages are the leading
            # run, so they are the system parameter and nothing is moved.
            if msg.role == "system":
                system_parts.append(msg.content)
            else:
                # The role check leaves only user and assistant turns here.
                role = "assistant" if msg.role == "assistant" else "user"
                anthropic_messages.append({"role": role, "content": msg.content or ""})
        return "\n\n".join(system_parts), anthropic_messages

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Invoke the model with the async client.

        Raises:
            DegradedResponse: when the Anthropic client raises an APIError
                or returns no text block; the original exception is chained.
        """
        self._check_context_window_usage(messages)
        self._enforce_model_capability()
        kwargs, schema = self._request_options(kwargs)
        system_prompt, anthropic_messages = self._prepare_messages(messages)
        # pop so a caller-supplied max_tokens is not passed twice.
        max_tokens = kwargs.pop("max_tokens", 2048)
        sdk_kwargs = self._sdk_kwargs(kwargs, schema)

        async def _call() -> Message:
            try:
                response = await self.async_client.messages.create(
                    model=self.model_name,
                    system=system_prompt,
                    messages=anthropic_messages,
                    max_tokens=max_tokens,
                    **sdk_kwargs,
                )
            except anthropic.APIError as e:
                raise DegradedResponse.classify(e, provider="anthropic") from e
            return _reply_of(response)

        async with self._invocation(messages) as call:
            self._emit_request(
                messages,
                _payload_roles(system_prompt, anthropic_messages),
                response_schema=schema,
            )
            return call.completed(await self._resilience.invoke_async(_call))

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """Invoke the model with the sync client; the SDK-native timeout bounds the call.

        Raises:
            DegradedResponse: when the Anthropic client raises an APIError
                or returns no text block; the original exception is chained.
        """
        self._check_context_window_usage(messages)
        self._enforce_model_capability()
        kwargs, schema = self._request_options(kwargs)
        system_prompt, anthropic_messages = self._prepare_messages(messages)
        max_tokens = kwargs.pop("max_tokens", 2048)
        sdk_kwargs = self._sdk_kwargs(kwargs, schema)
        with self._invocation(messages) as call:
            self._emit_request(
                messages,
                _payload_roles(system_prompt, anthropic_messages),
                response_schema=schema,
            )
            try:
                response = self.sync_client.messages.create(
                    model=self.model_name,
                    system=system_prompt,
                    messages=anthropic_messages,
                    max_tokens=max_tokens,
                    **sdk_kwargs,
                )
            except anthropic.APIError as e:
                raise DegradedResponse.classify(e, provider="anthropic") from e
            return call.completed(_reply_of(response))

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        """
        Stream the response asynchronously. The last chunk carries the
        usage record and stop reason of the stream's final message; after
        a text delta, the usage counted so far rides on a content-less
        chunk when it changed, so a stream that fails before its end is
        charged what the provider counted.

        Raises:
            DegradedResponse: when the Anthropic client raises an APIError,
                rather than yielding an error chunk.
        """
        self._enforce_model_capability()
        kwargs, schema = self._request_options(kwargs)
        system_prompt, anthropic_messages = self._prepare_messages(messages)
        # pop so a caller-supplied max_tokens is not passed twice.
        max_tokens = kwargs.pop("max_tokens", 2048)
        sdk_kwargs = self._sdk_kwargs(kwargs, schema)
        self._emit_request(
            messages,
            _payload_roles(system_prompt, anthropic_messages),
            response_schema=schema,
        )

        async def _call() -> AsyncIterator[Message]:
            try:
                async with self.async_client.messages.stream(
                    model=self.model_name,
                    system=system_prompt,
                    messages=anthropic_messages,
                    max_tokens=max_tokens,
                    **sdk_kwargs,
                ) as stream:
                    partial: Optional[Usage] = None
                    async for text in stream.text_stream:
                        yield Message(role="assistant", content=text)
                        counted = stream_partial_usage(_snapshot_usage(stream), partial)
                        if counted is not None:
                            partial = counted
                            yield Message(role="assistant", content="", usage=counted)
                    final = await stream.get_final_message()
            except anthropic.APIError as e:
                raise DegradedResponse.classify(e, provider="anthropic") from e
            # The final message carries the usage record and stop reason; the
            # stream's last chunk carries them.
            usage = usage_from_anthropic_response(final)
            if usage is not None:
                yield Message(role="assistant", content="", usage=usage)

        async for msg in self._resilience.stream_async(_call):
            yield msg

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        """Stream the response with the sync client.

        The SDK-native timeout bounds each read. As in astream, the last
        chunk carries the usage record and stop reason of the final message,
        and the usage counted so far rides on content-less chunks before it.

        Raises:
            DegradedResponse: when the Anthropic client raises an APIError,
                rather than yielding an error chunk.
        """
        self._enforce_model_capability()
        kwargs, schema = self._request_options(kwargs)
        system_prompt, anthropic_messages = self._prepare_messages(messages)
        max_tokens = kwargs.pop("max_tokens", 2048)
        sdk_kwargs = self._sdk_kwargs(kwargs, schema)
        self._emit_request(
            messages,
            _payload_roles(system_prompt, anthropic_messages),
            response_schema=schema,
        )
        try:
            with self.sync_client.messages.stream(
                model=self.model_name,
                system=system_prompt,
                messages=anthropic_messages,
                max_tokens=max_tokens,
                **sdk_kwargs,
            ) as stream:
                partial: Optional[Usage] = None
                for text in stream.text_stream:
                    yield Message(role="assistant", content=text)
                    counted = stream_partial_usage(_snapshot_usage(stream), partial)
                    if counted is not None:
                        partial = counted
                        yield Message(role="assistant", content="", usage=counted)
                final = stream.get_final_message()
        except anthropic.APIError as e:
            raise DegradedResponse.classify(e, provider="anthropic") from e
        usage = usage_from_anthropic_response(final)
        if usage is not None:
            yield Message(role="assistant", content="", usage=usage)

    def control_token_texts(self) -> frozenset[str]:
        """An empty set: the wire carries each role as structure, never as text.

        Anthropic's Messages API sends each role as a structured field, so no message text
        can spell a turn marker.
        """
        return frozenset()

    def get_model_capabilities(self) -> ModelCapabilities:
        """Describe the model's known capabilities.

        guaranteed_concurrent_calls is 1000, the connection pool of the
        anthropic SDK client the adapter builds.
        """
        return ModelCapabilities(
            streaming=True,
            tool_calling=False,
            vision=False,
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

    def chat(self, messages: List[Message], temperature: float = 0.7) -> str:
        """Convenience wrapper that returns the response text."""
        response_message = self.invoke(messages, temperature=temperature)
        return response_message.content
