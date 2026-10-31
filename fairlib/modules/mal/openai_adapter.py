# <NOT_REVIEWED>
# fairlib.modules.mal/openai_adapter.py
"""
This module provides a robust, asynchronous-first adapter for interacting with
OpenAI's chat completion models, conforming to the AbstractChatModel interface.
"""

import os
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Tuple,
    cast,
)

if TYPE_CHECKING:
    import openai
    from openai import AsyncOpenAI, OpenAI
    from openai.types.chat import ChatCompletionMessageParam

    OPENAI_INSTALLED = True
else:
    try:
        import openai
        from openai import AsyncOpenAI, OpenAI

        OPENAI_INSTALLED = True
    except ImportError:
        openai = None
        OpenAI = None
        AsyncOpenAI = None
        OPENAI_INSTALLED = False

from fairlib.core.errors import AdapterError, DegradedResponse
from fairlib.core.events import FairlibEvent
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.limits import exact_isinstance, exact_str
from fairlib.core.log import get_logger
from fairlib.core.message import Message, Role, Usage
from fairlib.core.types import ModelCapabilities, ModelDescription
from fairlib.modules.mal.resilience import Resilience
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
    usage_from_openai_response,
)

logger = get_logger(__name__)


def _payload_roles(prepared: List["ChatCompletionMessageParam"]) -> List[Role]:
    """The role of each prepared message, in the order the API receives them.

    Each name is passed as read; _emit_request refuses one outside the Role
    vocabulary at run time.
    """
    return [cast(Role, str(entry["role"])) for entry in prepared]


# Marks a field the SDK object does not carry at all.
_ABSENT = object()


def _unreadable(
    usage: Optional[Usage], what: str
) -> Tuple[Message, Optional[DegradedResponse]]:
    """The empty reply and the MALFORMED_RESPONSE failure, carrying usage, for a reply with what."""
    return Message(role="assistant", content="", usage=usage), (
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
        return Message(role="assistant", content="", usage=usage), None
    content = getattr(response_message, "content", _ABSENT)
    if response_message is _ABSENT or content is _ABSENT:
        return _unreadable(usage, "a choice the adapter cannot read")
    refused = refused_reply(
        getattr(response_message, "refusal", None), "openai", usage=usage
    )
    text = exact_str(content) if exact_isinstance(content, str) else ""
    reply = Message(
        role="assistant",
        content=reply_without_added_nulls(text, prepared, "openai", emit),
        usage=usage,
    )
    return reply, refused


class OpenAIAdapter(AbstractChatModel):
    """Adapter for OpenAI chat models via the official openai library.

    Supports sync and async invocation and streaming. It declares neither
    tool_calling nor tool_results: it sends no tool definitions, and it
    refuses a role "tool" message and an assistant message carrying
    tool_calls (AbstractChatModel._checked_messages). A call's
    response_schema is sent as a strict json_schema response_format in the
    openai_strict dialect (fairlib.modules.mal.schema_dialects); the nulls
    strict mode makes the model write for unset optional fields are removed
    from the reply, and a stream carrying such a schema yields its text as
    one chunk, once they are removed.
    """

    # The API's own output-budget name, which max_tokens aliases onto.
    provider_option_names = frozenset({"max_completion_tokens"})
    provider_option_aliases = MappingProxyType({"max_completion_tokens": "max_tokens"})

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gpt-4o",
        timeout: Optional[float] = None,
        options: Optional[Dict[str, Any]] = None,
    ):
        """
        Args:
            api_key: OpenAI API key; read from OPENAI_API_KEY when omitted.
            model_name: OpenAI model to call.
            timeout: Wall-clock deadline in seconds per call; None means
                no deadline.
            options: Generation options applied to every call; call options
                override these defaults.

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
            provider="openai", timeout=timeout, emit=self._emit_event
        )
        self.timeout = self._resilience.timeout
        # The SDK-native timeout is what cancels a hung request (the SDK
        # default is 600s); the async Resilience deadline sits on top of it.
        self.sync_client = OpenAI(api_key=resolved_api_key, timeout=self.timeout)
        self.async_client = AsyncOpenAI(api_key=resolved_api_key, timeout=self.timeout)
        self.model_name = model_name
        self.options = self._normalize_token_budget(
            self._checked_persisted_options(options or {})
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter=type(self).__name__,
            model_name=self.model_name,
            provider="openai",
            adapter_kwargs={"options": dict(self.options)},
        )

    def _normalize_token_budget(self, options: Dict[str, Any]) -> Dict[str, Any]:
        """Alias max_tokens onto max_completion_tokens.

        The options were held to the option rule, which refuses both
        spellings in one mapping, so at most one is present.
        """
        if "max_tokens" in options:
            options = dict(options)
            options["max_completion_tokens"] = options.pop("max_tokens")
        return options

    def _prepare_messages(
        self, messages: List[Message]
    ) -> List["ChatCompletionMessageParam"]:
        """Convert Message objects to the dict shape the OpenAI API expects.

        The messages are sent as given, in order; the role contract is
        checked first, so no tool turn and no late system message reaches
        the API.
        """
        self._checked_messages(messages)
        self._refuse_images_without_vision(messages)
        prepared_messages: List[Dict[str, Any]] = []
        for msg in messages:
            msg_dict: Dict[str, Any] = {
                "role": msg.role,
                "content": msg.content or "",
            }
            if msg.name:
                msg_dict["name"] = msg.name
            prepared_messages.append(msg_dict)
        return cast("List[ChatCompletionMessageParam]", prepared_messages)

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        """Why strict mode cannot constrain a reply to schema (the openai_strict dialect)."""
        return schema_refusal(schema, OPENAI_STRICT)

    def _request_options(
        self, kwargs: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Optional[PreparedSchema]]:
        """Merge call options over the stored ones; stop sequences add up.

        A call-time max_tokens overrides a stored budget; a call's stop
        sequences add to the construction stop (_merged_option_layers). A
        call's response_schema becomes the strict response_format; the
        schema as passed and as sent are returned beside the options.
        """
        call = self._normalize_token_budget(self._checked_call_options(kwargs))
        schema = self._call_response_schema(call)
        options = self._merged_option_layers(self.options, call)
        prepared = None
        if schema is not None:
            prepared = prepared_schema(schema, OPENAI_STRICT)
            options["response_format"] = strict_response_format(prepared)
        return options, schema, prepared

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Invoke the model synchronously; the SDK-native timeout bounds the call.

        Raises:
            DegradedResponse: when the OpenAI client raises; the original
                exception is chained. MALFORMED_RESPONSE, carrying the
                reply's usage, when the reply is the model's refusal or
                carries no choice.
        """
        self._check_context_window_usage(messages)
        self._enforce_model_capability()
        kwargs, schema, prepared = self._request_options(kwargs)
        openai_messages = self._prepare_messages(messages)
        with self._invocation(messages) as call:
            self._emit_request(
                messages, _payload_roles(openai_messages), response_schema=schema
            )
            try:
                response = self.sync_client.chat.completions.create(
                    model=self.model_name, messages=openai_messages, **kwargs
                )
                reply, refused = _reply_message(response, prepared, self._emit_event)
            except Exception as e:
                raise DegradedResponse.classify(e, provider="openai") from e
            if refused is not None:
                raise refused
            return call.completed(reply)

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Invoke the model with the async client.

        Raises:
            DegradedResponse: when the OpenAI client raises; the original
                exception is chained. MALFORMED_RESPONSE, carrying the
                reply's usage, when the reply is the model's refusal or
                carries no choice.
        """
        self._check_context_window_usage(messages)
        self._enforce_model_capability()
        kwargs, schema, prepared = self._request_options(kwargs)

        async with self._invocation(messages) as call:
            openai_messages = self._prepare_messages(messages)
            self._emit_request(
                messages, _payload_roles(openai_messages), response_schema=schema
            )

            async def _call() -> Message:
                try:
                    response = await self.async_client.chat.completions.create(
                        model=self.model_name, messages=openai_messages, **kwargs
                    )
                    reply, refused = _reply_message(
                        response, prepared, self._emit_event
                    )
                except Exception as e:
                    raise DegradedResponse.classify(e, provider="openai") from e
                if refused is not None:
                    raise refused
                return reply

            return call.completed(await self._resilience.invoke_async(_call))

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        """
        Stream the response synchronously; the SDK-native timeout bounds
        each read, so a stalled stream raises a typed TIMEOUT. The stream
        asks for the usage record (stream_options include_usage), and the
        last chunk carries it with the finish reason.

        Raises:
            DegradedResponse: when the OpenAI client raises, rather than
                yielding an error chunk. MALFORMED_RESPONSE, carrying the
                stream's usage, when the reply is the model's refusal.
        """
        self._enforce_model_capability()
        kwargs, schema, prepared = self._request_options(kwargs)
        openai_messages = self._prepare_messages(messages)
        self._emit_request(
            messages, _payload_roles(openai_messages), response_schema=schema
        )
        tally = OpenAIStreamTally()
        held = prepared is not None and prepared.adds_nulls
        parts: List[str] = []
        try:
            stream = self.sync_client.chat.completions.create(
                model=self.model_name,
                messages=openai_messages,
                stream=True,
                stream_options={"include_usage": True},
                **kwargs,
            )
            for chunk in stream:
                text = tally.text(chunk)
                if text and held:
                    parts.append(text)
                elif text:
                    yield Message(role="assistant", content=text)
        except Exception as e:
            raise DegradedResponse.classify(e, provider="openai") from e
        refused = refused_reply(tally.refusal(), "openai", usage=tally.usage())
        if refused is not None:
            raise refused
        if parts:
            whole = reply_without_added_nulls(
                "".join(parts), prepared, "openai", self._emit_event
            )
            yield Message(role="assistant", content=whole or "")
        usage = tally.usage()
        if usage is not None:
            yield Message(role="assistant", content="", usage=usage)

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        """
        Stream the response asynchronously. As in stream, the last chunk
        carries the usage record with the finish reason.

        Raises:
            DegradedResponse: when the OpenAI client raises, rather than
                yielding an error chunk. MALFORMED_RESPONSE, carrying the
                stream's usage, when the reply is the model's refusal.
        """
        self._enforce_model_capability()
        kwargs, schema, prepared = self._request_options(kwargs)
        openai_messages = self._prepare_messages(messages)
        self._emit_request(
            messages, _payload_roles(openai_messages), response_schema=schema
        )
        held = prepared is not None and prepared.adds_nulls

        async def _call() -> AsyncIterator[Message]:
            tally = OpenAIStreamTally()
            parts: List[str] = []
            try:
                stream = await self.async_client.chat.completions.create(
                    model=self.model_name,
                    messages=openai_messages,
                    stream=True,
                    stream_options={"include_usage": True},
                    **kwargs,
                )
                async for chunk in stream:
                    text = tally.text(chunk)
                    if text and held:
                        parts.append(text)
                    elif text:
                        yield Message(role="assistant", content=text)
            except Exception as e:
                raise DegradedResponse.classify(e, provider="openai") from e
            refused = refused_reply(tally.refusal(), "openai", usage=tally.usage())
            if refused is not None:
                raise refused
            if parts:
                whole = reply_without_added_nulls(
                    "".join(parts), prepared, "openai", self._emit_event
                )
                yield Message(role="assistant", content=whole or "")
            usage = tally.usage()
            if usage is not None:
                yield Message(role="assistant", content="", usage=usage)

        async for msg in self._resilience.stream_async(_call):
            yield msg

    def control_token_texts(self) -> frozenset[str]:
        """An empty set: the wire carries each role as structure, never as text.

        OpenAI's chat API sends each role as a structured field, so no message text
        can spell a turn marker.
        """
        return frozenset()

    def get_model_capabilities(self) -> ModelCapabilities:
        """Describe the model's known capabilities.

        guaranteed_concurrent_calls is 1000, the connection pool of the
        openai SDK client the adapter builds.
        """
        return ModelCapabilities(
            streaming=True,
            tool_calling=False,
            vision=False,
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
