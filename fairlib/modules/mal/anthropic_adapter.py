# mal/anthropic_adapter.py
"""
This module provides a robust, asynchronous-first adapter for interacting with
Anthropic's Claude models, conforming to the AbstractChatModel interface.
"""

import asyncio
import logging
import os
from typing import List, Dict, Any, Iterator, AsyncIterator, Tuple, Optional

# Guard for optional dependency
try:
    import anthropic
    from anthropic import Anthropic, AsyncAnthropic

    ANTHROPIC_INSTALLED = True
except ImportError:
    ANTHROPIC_INSTALLED = False

from fairlib.core.errors import AdapterError, DegradedResponse
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import AbstractChatModel, ModelDescription
from fairlib.core.message import Message
from fairlib.modules.mal.resilience import Resilience

logger = logging.getLogger(__name__)


class AnthropicAdapter(AbstractChatModel):
    """
    An adapter for interacting with Anthropic's Claude models.

    This class provides a robust, async-first implementation of the
    AbstractChatModel interface. It uses the official Anthropic Python library
    and correctly handles the separation of the system prompt for optimal
    performance with Claude models.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "claude-3-opus-20240229",
        timeout: Optional[float] = None,
    ):
        """
        Initializes the AnthropicAdapter.

        Args:
            api_key (Optional[str]): Your Anthropic API key. If not provided,
                                     it will be read from the ANTHROPIC_API_KEY
                                     environment variable.
            model_name (str): The name of the Anthropic model to use.
            timeout (Optional[float]): Wall-clock deadline in seconds for
                                       each call. Defaults to None, which
                                       means no deadline; pass a positive
                                       number of seconds to opt in.

        Raises:
            ImportError: If the 'anthropic' library is not installed.
            AdapterError: If the API key is not provided either directly or as
                          an environment variable.
            ConfigurationError: If timeout is zero, negative, NaN, or
                                non-numeric. None is valid and means no
                                deadline.
        """
        if not ANTHROPIC_INSTALLED:
            from fairlib.core.optional_deps import missing_extra_error

            missing_extra_error(
                purpose="AnthropicAdapter",
                package="anthropic",
                install="pip install anthropic",
            )

        resolved_api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not resolved_api_key:
            raise AdapterError(
                "Anthropic API key not found. Please provide it directly or set the ANTHROPIC_API_KEY environment variable.",
                provider="anthropic",
            )

        self._resilience = Resilience(provider="anthropic", timeout=timeout)
        # Read by the SDK clients below and by callers inspecting the
        # adapter; the async wait_for layer reads the same value through
        # self._resilience.
        self.timeout = self._resilience.timeout
        # The SDK-native timeout is what actually cancels a hung request
        # (the SDK otherwise defaults to 600s); the async resilience
        # wrapper is belt-and-suspenders on top of it.
        self.sync_client = Anthropic(api_key=resolved_api_key, timeout=self.timeout)
        self.async_client = AsyncAnthropic(
            api_key=resolved_api_key, timeout=self.timeout
        )
        self.model_name = model_name

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter=type(self).__name__,
            model_name=self.model_name,
            provider="anthropic",
            adapter_kwargs={},
        )

    def _prepare_messages(
        self, messages: List[Message]
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Helper to convert framework messages to Anthropic's format.

        Anthropic's API requires the system prompt to be a separate, top-level
        parameter rather than part of the messages list. This method handles
        that separation.

        Returns:
            A tuple containing the system prompt string and the list of user/assistant
            messages.
        """
        # Collect all system messages into the system prompt;
        # Anthropic only allows system as a top-level parameter.
        system_parts = []
        non_system = []
        for msg in messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            elif msg.role == "tool" and not msg.tool_call_id:
                # Native tool-result normalization: Anthropic has no "tool"
                # role, and an unkeyed result cannot form a tool_result
                # block - degrade it into the hoisted system prompt, the
                # same place a text observation lives.
                system_parts.append(msg.content or "")
            else:
                non_system.append(msg)
        system_prompt = "\n\n".join(system_parts)

        # Convert the remaining Message objects to the required dictionary
        # format. Keyed tool results become Anthropic's native shape: one
        # user turn whose content is a tool_result block per result. A turn
        # that issued N tool calls commits N observation messages in a row,
        # and Anthropic requires all their tool_result blocks in a SINGLE
        # user turn (consecutive user turns violate role alternation), so a
        # contiguous run of role="tool" messages coalesces into one entry.
        anthropic_messages: List[Dict[str, Any]] = []
        tool_result_run: List[Dict[str, Any]] = []

        def _flush_tool_run() -> None:
            if tool_result_run:
                anthropic_messages.append(
                    {"role": "user", "content": list(tool_result_run)}
                )
                tool_result_run.clear()

        for msg in non_system:
            if msg.role == "tool":
                tool_result_run.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": msg.tool_call_id,
                        "content": msg.content or "",
                    }
                )
            else:
                _flush_tool_run()
                anthropic_messages.append(
                    {"role": msg.role, "content": msg.content or ""}
                )
        _flush_tool_run()
        return system_prompt, anthropic_messages

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Asynchronously invokes the model to get a single response.

        Raises:
            DegradedResponse: when the Anthropic client raises an APIError.
                A subclass of AdapterError carrying the classification and
                recovery policy; the original exception is chained via
                __cause__.
        """
        self._check_context_window_usage(messages)
        system_prompt, anthropic_messages = self._prepare_messages(messages)
        # pop (not get) so a caller-supplied max_tokens is not passed twice -
        # a duplicate-kwarg TypeError would escape the typed contract below.
        max_tokens = kwargs.pop("max_tokens", 2048)

        # The SDK-native timeout on the client is the real bound; the
        # resilience wrapper is async belt-and-suspenders.
        async def _call() -> Message:
            try:
                response = await self.async_client.messages.create(
                    model=self.model_name,
                    system=system_prompt,
                    messages=anthropic_messages,
                    max_tokens=max_tokens,
                    **kwargs,
                )
            except anthropic.APIError as e:
                raise DegradedResponse.classify(e, provider="anthropic") from e
            # The text lives in the first content block. An empty content
            # list or a non-text leading block (e.g. tool_use) is a
            # malformed reply for this chat contract - surface it typed,
            # not as an IndexError.
            if not response.content or not hasattr(response.content[0], "text"):
                raise DegradedResponse.for_kind(
                    DegradedResponse.Kind.MALFORMED_RESPONSE,
                    "Anthropic returned a response with no text content block.",
                    provider="anthropic",
                    raw_output=str(response.content),
                )
            return Message(role="assistant", content=response.content[0].text)

        return await self._resilience.invoke_async(_call)

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Synchronously invokes the model by running the async version.
        """
        return asyncio.run(self.ainvoke(messages, **kwargs))

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        """
        Asynchronously streams the model's response chunk by chunk.

        Raises:
            DegradedResponse: when the Anthropic client raises an APIError,
                instead of yielding an error-prose chunk, so consumers
                react to a typed signal rather than to message text.
        """
        system_prompt, anthropic_messages = self._prepare_messages(messages)
        # pop (not get): see ainvoke - avoids a duplicate-kwarg TypeError.
        max_tokens = kwargs.pop("max_tokens", 2048)

        async def _call() -> AsyncIterator[Message]:
            try:
                async with self.async_client.messages.stream(
                    model=self.model_name,
                    system=system_prompt,
                    messages=anthropic_messages,
                    max_tokens=max_tokens,
                    **kwargs,
                ) as stream:
                    async for text in stream.text_stream:
                        yield Message(role="assistant", content=text)
            except anthropic.APIError as e:
                raise DegradedResponse.classify(e, provider="anthropic") from e

        async for msg in self._resilience.stream_async(_call):
            yield msg

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        """
        Synchronously streams the model's response by wrapping the async streamer.
        """

        async def get_chunks():
            async for chunk in self.astream(messages, **kwargs):
                yield chunk

        loop = asyncio.get_event_loop()
        gen = get_chunks()
        while True:
            try:
                yield loop.run_until_complete(gen.__anext__())
            except StopAsyncIteration:
                break

    def bind_event_bus(self, bus: AbstractEventBus) -> None:
        self._resilience.bind_event_bus(bus)

    def get_model_capabilities(self) -> Dict[str, Any]:
        """
        Returns a dictionary of the model's known capabilities.
        """
        return {
            "supports_streaming": True,
            "supports_async": True,
            "supports_system_prompt": True,
            "max_context_window": 200000,  # Example for claude-3-opus
        }

    # The 'chat' method from the base class is often sufficient, but providing
    # a concrete implementation here ensures it uses the adapter's logic correctly.
    def chat(self, messages: List[Message], temperature: float = 0.7) -> str:
        """A simplified chat method for convenience."""
        response_message = self.invoke(messages, temperature=temperature)
        return response_message.content
