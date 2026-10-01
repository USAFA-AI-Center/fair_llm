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
    Dict,
    Iterator,
    List,
    Optional,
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
from fairlib.core.interfaces.llm import (
    AbstractChatModel,
    ModelCapabilities,
    ModelDescription,
)
from fairlib.core.log import get_logger
from fairlib.core.message import Message, Role
from fairlib.modules.mal.resilience import Resilience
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


class OpenAIAdapter(AbstractChatModel):
    """Adapter for OpenAI chat models via the official openai library.

    Supports sync and async invocation and streaming. It declares neither
    tool_calling nor tool_results: it sends no tool definitions, and it
    refuses a role "tool" message and an assistant message carrying
    tool_calls (AbstractChatModel._checked_messages).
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
            ImportError: If openai is not installed.
            AdapterError: If no API key is available.
            ConfigurationError: If timeout is zero, negative, NaN, or
                non-numeric.
        """
        if not OPENAI_INSTALLED:
            raise ImportError(
                "The 'openai' library is not installed. "
                "Please install it with `pip install openai` to use this adapter."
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

    def _request_options(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Merge call options over the stored ones; stop sequences add up.

        A call-time max_tokens overrides a stored budget; a call's stop
        sequences add to the construction stop (_merged_option_layers).
        """
        call = self._normalize_token_budget(self._checked_call_options(kwargs))
        return self._merged_option_layers(self.options, call)

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Invoke the model synchronously; the SDK-native timeout bounds the call.

        Raises:
            DegradedResponse: when the OpenAI client raises; the original
                exception is chained.
        """
        self._check_context_window_usage(messages)
        self._enforce_model_capability()
        kwargs = self._request_options(kwargs)
        openai_messages = self._prepare_messages(messages)
        with self._invocation(messages) as call:
            self._emit_request(messages, _payload_roles(openai_messages))
            try:
                response = self.sync_client.chat.completions.create(
                    model=self.model_name, messages=openai_messages, **kwargs
                )
                response_message = response.choices[0].message
                return call.completed(
                    Message(
                        role="assistant",
                        content=response_message.content,
                        usage=usage_from_openai_response(response),
                    )
                )
            except Exception as e:
                raise DegradedResponse.classify(e, provider="openai") from e

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Invoke the model with the async client.

        Raises:
            DegradedResponse: when the OpenAI client raises; the original
                exception is chained.
        """
        self._check_context_window_usage(messages)
        self._enforce_model_capability()
        kwargs = self._request_options(kwargs)

        with self._invocation(messages) as call:
            openai_messages = self._prepare_messages(messages)
            self._emit_request(messages, _payload_roles(openai_messages))

            async def _call() -> Message:
                try:
                    response = await self.async_client.chat.completions.create(
                        model=self.model_name, messages=openai_messages, **kwargs
                    )
                    response_message = response.choices[0].message
                    return Message(
                        role="assistant",
                        content=response_message.content,
                        usage=usage_from_openai_response(response),
                    )
                except Exception as e:
                    raise DegradedResponse.classify(e, provider="openai") from e

            return call.completed(await self._resilience.invoke_async(_call))

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        """
        Stream the response synchronously; the SDK-native timeout bounds
        each read, so a stalled stream raises a typed TIMEOUT. The stream
        asks for the usage record (stream_options include_usage), and the
        last chunk carries it with the finish reason.

        Raises:
            DegradedResponse: when the OpenAI client raises, rather than
                yielding an error chunk.
        """
        self._enforce_model_capability()
        kwargs = self._request_options(kwargs)
        openai_messages = self._prepare_messages(messages)
        self._emit_request(messages, _payload_roles(openai_messages))
        tally = OpenAIStreamTally()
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
                if text:
                    yield Message(role="assistant", content=text)
        except Exception as e:
            raise DegradedResponse.classify(e, provider="openai") from e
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
                yielding an error chunk.
        """
        self._enforce_model_capability()
        kwargs = self._request_options(kwargs)
        openai_messages = self._prepare_messages(messages)
        self._emit_request(messages, _payload_roles(openai_messages))

        async def _call() -> AsyncIterator[Message]:
            tally = OpenAIStreamTally()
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
                    if text:
                        yield Message(role="assistant", content=text)
            except Exception as e:
                raise DegradedResponse.classify(e, provider="openai") from e
            usage = tally.usage()
            if usage is not None:
                yield Message(role="assistant", content="", usage=usage)

        async for msg in self._resilience.stream_async(_call):
            yield msg

    def get_model_capabilities(self) -> ModelCapabilities:
        """Describe the model's known capabilities."""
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
        )
