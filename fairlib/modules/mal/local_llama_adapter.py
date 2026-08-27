# fairlib.modules.mal/local_llama_adapter.py
"""
This module provides a model adapter for connecting to local language models
served by the Ollama platform.

This adapter requires a running Ollama instance. To run a model, execute a
command in your terminal like: ollama run llama3

It also requires the httpx library for async HTTP requests.
You can install it with: pip install httpx
"""

import asyncio
import json
import logging
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional
from urllib.parse import urlsplit, urlunsplit

from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import AbstractChatModel, ModelDescription
from fairlib.core.message import Message
from fairlib.modules.mal.resilience import Resilience

logger = logging.getLogger(__name__)

# Guard for optional dependency
try:
    import httpx

    HTTPX_INSTALLED = True
except ImportError:
    HTTPX_INSTALLED = False


def _redact_host_userinfo(host: str) -> str:
    """Drop userinfo before the last @ for safe error text."""
    if "@" not in host:
        return host
    if "//" in host:
        scheme, _, rest = host.partition("//")
        return f"{scheme}//{rest.rpartition('@')[2]}"
    return host.rpartition("@")[2]


def _parse_ollama_host(host: str) -> str:
    """Return a credential-free http(s) host URL or raise ConfigurationError."""
    if not isinstance(host, str):
        raise ConfigurationError(
            f"Ollama host URL must be a str; got {type(host).__name__}."
        )
    host = host.strip().rstrip("/")
    try:
        parsed = urlsplit(host)
    except ValueError as exc:
        raise ConfigurationError(
            f"Ollama host URL is invalid: {_redact_host_userinfo(host)!r}"
        ) from exc
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigurationError(
            "Ollama host URL must be an http or https URL with a host; "
            f"got {_redact_host_userinfo(host)!r}."
        )
    if "@" in parsed.netloc:
        raise ConfigurationError(
            "Ollama host URL must not embed credentials; "
            f"got {_redact_host_userinfo(host)!r}."
        )
    if not parsed.hostname:
        raise ConfigurationError(
            f"Ollama host URL is invalid: {_redact_host_userinfo(host)!r}."
        )
    try:
        port = parsed.port
    except ValueError as exc:
        raise ConfigurationError(
            f"Ollama host URL has an invalid port: {_redact_host_userinfo(host)!r}."
        ) from exc
    if port is not None and not (1 <= port <= 65535):
        raise ConfigurationError(
            f"Ollama host URL has an invalid port: {_redact_host_userinfo(host)!r}."
        )
    safe_host = urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", "")
    ).rstrip("/")
    if not safe_host:
        raise ConfigurationError(
            f"Ollama host URL is invalid: {_redact_host_userinfo(host)!r}"
        )
    return safe_host


class OllamaAdapter(AbstractChatModel):
    """
    An adapter for interacting with local models via the Ollama API.

    This class handles communication with an Ollama server's '/api/chat'
    endpoint, supporting single-shot and streaming interactions in both a
    synchronous and asynchronous manner. It is designed to be a robust and
    performant component of the Model Abstraction Layer (MAL).
    """

    def __init__(
        self,
        model_name: str = "llama3",
        host: str = "http://localhost:11434",
        timeout: Optional[float] = None,
    ):
        """
        Initializes the OllamaAdapter.

        Args:
            model_name (str): The name of the model to use that is served by
                              Ollama (e.g., "llama3", "mistral").
            host (str): The URL of the running Ollama server.
            timeout (Optional[float]): Wall-clock deadline in seconds for
                                       each call. Defaults to None, which
                                       means no deadline; pass a positive
                                       number of seconds to opt in.

        Raises:
            ImportError: If the 'httpx' library is not installed.
            ConfigurationError: If timeout is zero, negative, NaN, or
                                non-numeric. None is valid and means no
                                deadline.
        """
        if not HTTPX_INSTALLED:
            from fairlib.core.optional_deps import missing_extra_error

            missing_extra_error(
                install="pip install httpx",
                purpose="OllamaAdapter",
                package="httpx",
            )
        self.model_name = model_name
        self.host = _parse_ollama_host(host)
        self.api_url = f"{self.host}/api/chat"
        self._resilience = Resilience(provider="ollama", timeout=timeout)
        self.timeout = self._resilience.timeout
        # httpx interprets timeout=None as unbounded, matching the default.
        self.client = httpx.AsyncClient(timeout=self.timeout)
        logger.info(
            "OllamaAdapter initialized for model '%s' at '%s'",
            self.model_name,
            self.api_url,
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter=type(self).__name__,
            model_name=self.model_name,
            provider="ollama",
            adapter_kwargs={"host": self.host},
        )

    def _prepare_payload(
        self, messages: List[Message], stream: bool, **kwargs: Any
    ) -> Dict[str, Any]:
        """Helper to create the JSON payload for the Ollama API."""
        # The Ollama API expects a list of dictionaries, not our Message objects.
        # Native tool-result normalization: local chat models are prompted by
        # text planners, so a role="tool" observation degrades to the
        # system-text shape those prompts teach (template support for a tool
        # role is model-dependent and unkeyed results have no pairing).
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
        Makes a single, asynchronous call to the Ollama chat endpoint.

        Raises:
            DegradedResponse: on connection failure or non-2xx response
                from the Ollama server. A subclass of AdapterError carrying
                the classification and recovery policy; the original
                exception is chained.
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
            # httpx.TimeoutException covers the transport's own timer
            # (ReadTimeout etc.) winning the race against the outer
            # wait_for - both must surface as the same typed TIMEOUT.
            except (
                httpx.ConnectError,
                httpx.HTTPStatusError,
                httpx.TimeoutException,
            ) as e:
                raise DegradedResponse.classify(e, provider="ollama") from e

        return await self._resilience.invoke_async(_call)

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Makes a single, synchronous call by wrapping the async version.
        This is suitable for testing or scripts that are not fully async.
        """
        # This is a simple way to run an async method from a sync context.
        return asyncio.run(self.ainvoke(messages, **kwargs))

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        """
        Creates an asynchronous generator that streams chunks of the model's response.

        Raises:
            DegradedResponse: on connection failure or non-2xx response
                from the Ollama server, instead of yielding an error-prose
                chunk, so consumers react to a typed signal rather than to
                message text.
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
            # See ainvoke: transport timeouts classify to the same typed
            # TIMEOUT as the resilience layer's per-chunk deadline.
            except (
                httpx.ConnectError,
                httpx.HTTPStatusError,
                httpx.TimeoutException,
            ) as e:
                raise DegradedResponse.classify(e, provider="ollama") from e

        async for msg in self._resilience.stream_async(_call):
            yield msg

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        """
        Creates a synchronous generator by wrapping the async streamer.
        """

        async def get_chunks():
            async for chunk in self.astream(messages, **kwargs):
                yield chunk

        # This approach runs the async generator until it's exhausted.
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
        Returns a dictionary describing the capabilities of the model.
        """
        # Standard Ollama models do not support OpenAI-style function/tool calling.
        return {
            "function_calling": False,
            "tool_calling": False,
            "supports_streaming": True,
            "supports_async": True,
        }
