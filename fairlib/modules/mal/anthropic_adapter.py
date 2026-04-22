# mal/anthropic_adapter.py
"""
This module provides a robust, asynchronous-first adapter for interacting with
Anthropic's Claude models, conforming to the AbstractChatModel interface.
"""
import asyncio
import logging
import os
from typing import List, Dict, Any, Iterator, AsyncIterator, Tuple, Optional, TYPE_CHECKING

# Guard for optional dependency
try:
    import anthropic
    from anthropic import Anthropic, AsyncAnthropic
    ANTHROPIC_INSTALLED = True
except ImportError:
    ANTHROPIC_INSTALLED = False

from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.message import Message

if TYPE_CHECKING:
    from pydantic import BaseModel

logger = logging.getLogger(__name__)

class AnthropicAdapter(AbstractChatModel):
    """
    An adapter for interacting with Anthropic's Claude models.

    This class provides a robust, async-first implementation of the
    AbstractChatModel interface. It uses the official Anthropic Python library
    and correctly handles the separation of the system prompt for optimal
    performance with Claude models.
    """
    def __init__(self, api_key: Optional[str] = None, model_name: str = "claude-3-opus-20240229"):
        """
        Initializes the AnthropicAdapter.

        Args:
            api_key (Optional[str]): Your Anthropic API key. If not provided,
                                     it will be read from the ANTHROPIC_API_KEY
                                     environment variable.
            model_name (str): The name of the Anthropic model to use.

        Raises:
            ImportError: If the 'anthropic' library is not installed.
            ValueError: If the API key is not provided either directly or as
                        an environment variable.
        """
        if not ANTHROPIC_INSTALLED:
            raise ImportError(
                "The 'anthropic' library is not installed. "
                "Please install it with `pip install anthropic` to use this adapter."
            )

        resolved_api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not resolved_api_key:
            raise ValueError("Anthropic API key not found. Please provide it directly or set the ANTHROPIC_API_KEY environment variable.")

        # Initialize both clients for sync and async methods
        self.sync_client = Anthropic(api_key=resolved_api_key)
        self.async_client = AsyncAnthropic(api_key=resolved_api_key)
        self.model_name = model_name

    def _prepare_messages(self, messages: List[Message]) -> Tuple[str, List[Dict[str, Any]]]:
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
            else:
                non_system.append(msg)
        system_prompt = "\n\n".join(system_parts)

        # Convert the remaining Message objects to the required dictionary format.
        anthropic_messages = [{"role": msg.role, "content": msg.content or ""} for msg in non_system]
        return system_prompt, anthropic_messages

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Asynchronously invokes the model to get a single response.
        """
        self._check_context_window_usage(messages)
        system_prompt, anthropic_messages = self._prepare_messages(messages)
        try:
            # Use the async client for a non-blocking API call
            response = await self.async_client.messages.create(
                model=self.model_name,
                system=system_prompt,
                messages=anthropic_messages,
                max_tokens=kwargs.get("max_tokens", 2048),
                **kwargs
            )
            # The main content is in the first block of the response content list
            content = response.content[0].text
            return Message(role="assistant", content=content)
        except anthropic.APIError as e:
            error_msg = f"An error occurred with the Anthropic API (ainvoke): {e}"
            print(error_msg)
            return Message(role="assistant", content=error_msg)

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Synchronously invokes the model by running the async version.
        """
        return asyncio.run(self.ainvoke(messages, **kwargs))

    async def astream(self, messages: List[Message], **kwargs: Any) -> AsyncIterator[Message]:
        """
        Asynchronously streams the model's response chunk by chunk.
        """
        system_prompt, anthropic_messages = self._prepare_messages(messages)
        try:
            # Use the async client's streaming context manager
            async with self.async_client.messages.stream(
                model=self.model_name,
                system=system_prompt,
                messages=anthropic_messages,
                max_tokens=kwargs.get("max_tokens", 2048),
                **kwargs
            ) as stream:
                # Asynchronously iterate over the text chunks
                async for text in stream.text_stream:
                    yield Message(role="assistant", content=text)
        except anthropic.APIError as e:
            error_msg = f"An error occurred with the Anthropic API (astream): {e}"
            print(error_msg)
            yield Message(role="assistant", content=error_msg)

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

    def get_model_capabilities(self) -> Dict[str, Any]:
        """
        Returns a dictionary of the model's known capabilities.
        """
        return {
            "supports_streaming": True,
            "supports_async": True,
            "supports_system_prompt": True,
            "max_context_window": 200000, # Example for claude-3-opus
        }

    # The 'chat' method from the base class is often sufficient, but providing
    # a concrete implementation here ensures it uses the adapter's logic correctly.
    def chat(self, messages: List[Message], temperature: float = 0.7) -> str:
        """A simplified chat method for convenience."""
        response_message = self.invoke(messages, temperature=temperature)
        return response_message.content

    async def ainvoke_structured(
        self,
        messages: List[Message],
        schema: "type[BaseModel]",
        *,
        max_retries: int = 2,
        **kwargs: Any,
    ) -> "BaseModel":
        """Native Anthropic tool-use for guaranteed-shape structured output.

        Uses a single forced tool whose input_schema is the Pydantic schema.
        Anthropic's tool-use guarantees the model's output is a JSON object
        matching the declared schema (no markdown, no prose). Validation
        still runs via Pydantic; on failure we re-prompt with the error.
        """
        from pydantic import ValidationError
        from fairlib.core.errors import AdapterError

        system_prompt, anthropic_messages = self._prepare_messages(messages)
        schema_json = schema.model_json_schema()
        tool_name = f"emit_{schema.__name__.lower()}"
        tool_def = {
            "name": tool_name,
            "description": f"Emit a valid {schema.__name__} payload.",
            "input_schema": schema_json,
        }

        last_error: Optional[str] = None
        last_raw: Optional[str] = None

        for attempt in range(max_retries + 1):
            try:
                response = await self.async_client.messages.create(
                    model=self.model_name,
                    system=system_prompt,
                    messages=anthropic_messages,
                    tools=[tool_def],
                    tool_choice={"type": "tool", "name": tool_name},
                    max_tokens=kwargs.get("max_tokens", 2048),
                )
            except anthropic.APIError as e:
                raise AdapterError(
                    f"Anthropic API error during structured invoke: {e}",
                    provider="anthropic",
                ) from e

            tool_use_blocks = [
                b for b in response.content if getattr(b, "type", None) == "tool_use"
            ]
            if not tool_use_blocks:
                last_error = "Anthropic response did not contain a tool_use block."
                last_raw = repr(response.content)
            else:
                block = tool_use_blocks[0]
                last_raw = repr(block.input)
                try:
                    return schema.model_validate(block.input)
                except ValidationError as e:
                    last_error = f"Schema validation failed: {e}"

            logger.warning(
                "AnthropicAdapter.ainvoke_structured attempt %d/%d failed: %s",
                attempt + 1,
                max_retries + 1,
                last_error,
            )

            if attempt >= max_retries:
                break

            anthropic_messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous tool call could not be used. {last_error} "
                        "Re-emit a valid payload matching the tool's input_schema."
                    ),
                }
            )

        raise AdapterError(
            f"AnthropicAdapter.ainvoke_structured exhausted "
            f"{max_retries + 1} attempt(s). Last error: {last_error}",
            raw_output=last_raw,
            provider="anthropic",
        )