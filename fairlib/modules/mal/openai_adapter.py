# fairlib.modules.mal/openai_adapter.py
"""
This module provides a robust, asynchronous-first adapter for interacting with
OpenAI's chat completion models, conforming to the AbstractChatModel interface.
"""

import logging
import os
from typing import List, Dict, Any, AsyncIterator, Iterator, Optional

# Guard for optional dependency
try:
    import openai
    from openai import OpenAI, AsyncOpenAI

    OPENAI_INSTALLED = True
except ImportError:
    openai = None
    OpenAI = None
    AsyncOpenAI = None
    OPENAI_INSTALLED = False

from fairlib.core.errors import AdapterError, DegradedResponse
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import AbstractChatModel, ModelDescription
from fairlib.core.message import Message
from fairlib.modules.mal.resilience import Resilience

logger = logging.getLogger(__name__)


class OpenAIAdapter(AbstractChatModel):
    """
    An adapter for interacting with OpenAI's chat models.

    This class provides a robust, async-first implementation of the
    AbstractChatModel interface. It uses the official OpenAI Python library
    and handles both synchronous and asynchronous operations for chat,
    streaming, and function/tool calling.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gpt-4o",
        timeout: Optional[float] = None,
    ):
        """
        Initializes the OpenAIAdapter.

        Args:
            api_key (Optional[str]): Your OpenAI API key. If not provided, it
                                     will be read from the OPENAI_API_KEY
                                     environment variable.
            model_name (str): The name of the OpenAI model to use.
            timeout (Optional[float]): Wall-clock deadline in seconds for
                                       each call. Defaults to None, which
                                       means no deadline; pass a positive
                                       number of seconds to opt in.

        Raises:
            ImportError: If the 'openai' library is not installed.
            AdapterError: If the API key is not provided either directly or as
                          an environment variable.
            ConfigurationError: If timeout is zero, negative, NaN, or
                                non-numeric. None is valid and means no
                                deadline.
        """
        if not OPENAI_INSTALLED:
            raise ImportError(
                "The 'openai' library is not installed. "
                "Please install it with `pip install openai` to use this adapter."
            )

        # Resolve API key from argument or environment variable
        resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not resolved_api_key:
            raise AdapterError(
                "OpenAI API key not found. Please provide it directly or set the OPENAI_API_KEY environment variable.",
                provider="openai",
            )

        self._resilience = Resilience(provider="openai", timeout=timeout)
        self.timeout = self._resilience.timeout
        # The SDK-native timeout is what actually cancels a hung request
        # (the SDK otherwise defaults to 600s); the async resilience
        # wrapper is belt-and-suspenders on top of it.
        self.sync_client = OpenAI(api_key=resolved_api_key, timeout=self.timeout)
        self.async_client = AsyncOpenAI(api_key=resolved_api_key, timeout=self.timeout)
        self.model_name = model_name

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter=type(self).__name__,
            model_name=self.model_name,
            provider="openai",
            adapter_kwargs={},
        )

    def _prepare_messages(self, messages: List[Message]) -> List[Dict[str, Any]]:
        """
        Helper to convert the framework's Message objects to the dictionary
        format required by the OpenAI API.
        """
        prepared_messages = []
        for msg in messages:
            # Native tool-result normalization: OpenAI accepts role="tool"
            # only when tool_call_id pairs it to a prior assistant tool_calls
            # entry. A keyed observation passes through natively below; an
            # UNKEYED role="tool" message would be rejected by the API, so it
            # degrades to the system-text observation shape instead.
            if msg.role == "tool" and not msg.tool_call_id:
                prepared_messages.append(
                    {"role": "system", "content": msg.content or ""}
                )
                continue
            msg_dict = {"role": msg.role, "content": msg.content or ""}
            # Add optional fields only if they are present in the source message
            if msg.name:
                msg_dict["name"] = msg.name

            # If the message from our history has tool_calls, include them.
            if msg.tool_calls:
                msg_dict["tool_calls"] = msg.tool_calls

            # tool_call_id is valid only on a role="tool" message; never
            # emit it onto system/user/assistant (OpenAI rejects that shape).
            if msg.role == "tool" and msg.tool_call_id:
                msg_dict["tool_call_id"] = msg.tool_call_id

            prepared_messages.append(msg_dict)
        return prepared_messages

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Synchronously invokes the model to get a single response.

        The wall-clock bound comes from the SDK-native timeout configured
        on the client.

        Raises:
            DegradedResponse: when the underlying OpenAI client raises. A
                subclass of AdapterError carrying the classification and
                recovery policy; the original exception is chained via
                __cause__ for debugging.
        """
        self._check_context_window_usage(messages)
        openai_messages = self._prepare_messages(messages)
        try:
            response = self.sync_client.chat.completions.create(
                model=self.model_name, messages=openai_messages, **kwargs
            )
            response_message = response.choices[0].message
            return Message(
                role="assistant",
                content=response_message.content,
                tool_calls=response_message.tool_calls,
            )
        except Exception as e:
            raise DegradedResponse.classify(e, provider="openai") from e

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Asynchronously invokes the model using a true async client.

        Raises:
            DegradedResponse: when the underlying OpenAI client raises. A
                subclass of AdapterError carrying the classification and
                recovery policy; the original exception is chained via
                __cause__ for debugging.
        """
        self._check_context_window_usage(messages)

        async def _call() -> Message:
            openai_messages = self._prepare_messages(messages)
            try:
                response = await self.async_client.chat.completions.create(
                    model=self.model_name, messages=openai_messages, **kwargs
                )
                response_message = response.choices[0].message
                return Message(
                    role="assistant",
                    content=response_message.content,
                    tool_calls=response_message.tool_calls,
                )
            except Exception as e:
                raise DegradedResponse.classify(e, provider="openai") from e

        return await self._resilience.invoke_async(_call)

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        """
        Streams the model's response chunk by chunk synchronously.

        The SDK-native timeout bounds each network read, so a stalled
        stream surfaces as a typed TIMEOUT while healthy chunks flow
        through as they arrive.

        Raises:
            DegradedResponse: when the underlying OpenAI client raises,
                instead of yielding an error-prose chunk, so consumers
                react to a typed signal rather than to message text.
        """
        openai_messages = self._prepare_messages(messages)
        try:
            stream = self.sync_client.chat.completions.create(
                model=self.model_name, messages=openai_messages, stream=True, **kwargs
            )
            for chunk in stream:
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    yield Message(role="assistant", content=delta.content)
        except Exception as e:
            raise DegradedResponse.classify(e, provider="openai") from e

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        """
        Asynchronously streams the model's response chunk by chunk.

        Raises:
            DegradedResponse: when the underlying OpenAI client raises,
                instead of yielding an error-prose chunk, so consumers
                react to a typed signal rather than to message text.
        """

        async def _call() -> AsyncIterator[Message]:
            openai_messages = self._prepare_messages(messages)
            try:
                stream = await self.async_client.chat.completions.create(
                    model=self.model_name,
                    messages=openai_messages,
                    stream=True,
                    **kwargs,
                )
                async for chunk in stream:
                    delta = chunk.choices[0].delta
                    if delta and delta.content:
                        yield Message(role="assistant", content=delta.content)
            except Exception as e:
                raise DegradedResponse.classify(e, provider="openai") from e

        async for msg in self._resilience.stream_async(_call):
            yield msg

    def bind_event_bus(self, bus: AbstractEventBus) -> None:
        self._resilience.bind_event_bus(bus)

    def get_model_capabilities(self) -> Dict[str, Any]:
        """
        Returns a dictionary of the model's known capabilities.
        """
        return {
            "supports_streaming": True,
            "supports_async": True,
            "supports_tool_calling": True,
            "max_context_window": 128000,  # Example for gpt-4-turbo
        }
