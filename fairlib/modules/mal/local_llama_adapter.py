"""Adapter for local models served by Ollama.

Requires a running Ollama instance (for example, ollama run llama3) and
the httpx library.
"""

import asyncio
import json
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional

from fairlib.core.errors import DegradedResponse
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.log import get_logger
from fairlib.core.message import Message
from fairlib.modules.mal.resilience import Resilience

logger = get_logger(__name__)

try:
    import httpx

    HTTPX_INSTALLED = True
except ImportError:
    HTTPX_INSTALLED = False


class OllamaAdapter(AbstractChatModel):
    """Chat adapter for an Ollama server's /api/chat endpoint.

    Supports single-shot and streaming calls, both sync and async.
    """

    def __init__(
        self,
        model_name: str = "llama3",
        host: str = "http://localhost:11434",
        timeout: Optional[float] = None,
    ):
        """
        Args:
            model_name: Name of a model served by Ollama, such as llama3.
            host: URL of the running Ollama server.
            timeout: Wall-clock deadline in seconds per call; None means
                no deadline.

        Raises:
            ImportError: If httpx is not installed.
            ConfigurationError: If timeout is zero, negative, NaN, or
                non-numeric.
        """
        if not HTTPX_INSTALLED:
            from fairlib.core.optional_deps import missing_extra_error

            missing_extra_error(
                install="pip install httpx",
                purpose="OllamaAdapter",
                package="httpx",
            )
        self.model_name = model_name
        self.api_url = f"{host.strip('/')}/api/chat"
        self._resilience = Resilience(provider="ollama", timeout=timeout)
        self.timeout = self._resilience.timeout
        # httpx interprets timeout=None as unbounded, matching the default.
        self.client = httpx.AsyncClient(timeout=self.timeout)
        logger.info(
            "OllamaAdapter initialized for model '%s' at '%s'",
            self.model_name,
            self.api_url,
        )

    def _prepare_payload(
        self, messages: List[Message], stream: bool, **kwargs: Any
    ) -> Dict[str, Any]:
        """Build the JSON payload for the Ollama chat endpoint."""
        # A role="tool" observation is sent as system text: local chat
        # templates do not reliably support a tool role, and the text
        # planners that drive these models teach the system-text shape.
        dict_messages = [
            {
                "role": "system" if msg.role == "tool" else msg.role,
                "content": msg.content,
            }
            for msg in messages
        ]

        return {
            "model": self.model_name,
            "messages": dict_messages,
            "stream": stream,
            "options": kwargs,
        }

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Make one asynchronous call to the Ollama chat endpoint.

        Raises:
            DegradedResponse: on connection failure, transport timeout, or
                a non-2xx response; the original exception is chained.
        """

        async def _call() -> Message:
            payload = self._prepare_payload(messages, stream=False, **kwargs)
            try:
                response = await self.client.post(self.api_url, json=payload)
                response.raise_for_status()
                response_data = response.json()
                assistant_message = response_data.get("message", {})
                return Message(
                    role=assistant_message.get("role", "assistant"),
                    content=assistant_message.get("content", "").strip(),
                )
            # httpx's own timeout must surface as the same typed TIMEOUT
            # as the outer wait_for deadline.
            except (
                httpx.ConnectError,
                httpx.HTTPStatusError,
                httpx.TimeoutException,
            ) as e:
                raise DegradedResponse.classify(e, provider="ollama") from e

        return await self._resilience.invoke_async(_call)

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """Synchronous wrapper around ainvoke."""
        return asyncio.run(self.ainvoke(messages, **kwargs))

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        """
        Stream chunks of the model's response asynchronously.

        Raises:
            DegradedResponse: on connection failure, transport timeout, or
                a non-2xx response, rather than yielding an error chunk.
        """

        async def _call() -> AsyncIterator[Message]:
            payload = self._prepare_payload(messages, stream=True, **kwargs)
            try:
                async with self.client.stream(
                    "POST", self.api_url, json=payload
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if line:
                            chunk = json.loads(line)
                            delta = chunk.get("message", {}).get("content", "")
                            if delta:
                                yield Message(role="assistant", content=delta)
            # As in ainvoke, transport timeouts classify to the same typed
            # TIMEOUT as the per-chunk deadline.
            except (
                httpx.ConnectError,
                httpx.HTTPStatusError,
                httpx.TimeoutException,
            ) as e:
                raise DegradedResponse.classify(e, provider="ollama") from e

        async for msg in self._resilience.stream_async(_call):
            yield msg

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        """Synchronous generator wrapping astream."""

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
        """Describe the model's capabilities."""
        # Ollama models do not support OpenAI-style function or tool calling.
        return {
            "function_calling": False,
            "tool_calling": False,
            "supports_streaming": True,
            "supports_async": True,
        }
