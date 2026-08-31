"""Adapter for local models served by Ollama.

Requires a running Ollama instance (for example, ollama run llama3) and
the httpx library.
"""

import asyncio
import base64
import json
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional
from urllib.parse import urlsplit, urlunsplit

from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import AbstractChatModel, ModelDescription
from fairlib.core.limits import exception_text, exception_type_name
from fairlib.core.log import get_logger
from fairlib.core.message import Message
from fairlib.modules.mal.resilience import Resilience

logger = get_logger(__name__)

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
    """Chat adapter for an Ollama server's /api/chat endpoint.

    Supports single-shot and streaming calls, both sync and async.
    """

    def __init__(
        self,
        model_name: str = "llama3",
        host: str = "http://localhost:11434",
        timeout: Optional[float] = None,
        vision: bool = False,
    ):
        """
        Args:
            model_name: Name of a model served by Ollama, such as llama3.
            host: URL of the running Ollama server.
            timeout: Wall-clock deadline in seconds per call; None means
                no deadline.
            vision: Whether the served model accepts images. The caller
                declares it because Ollama serves whatever model the name
                points at; the flag surfaces in get_model_capabilities so
                callers branch on capability, never on adapter type.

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
        self.vision = bool(vision)
        self.host = _parse_ollama_host(host)
        self.api_url = f"{self.host}/api/chat"
        self._resilience = Resilience(provider="ollama", timeout=timeout)
        self.timeout = self._resilience.timeout
        # httpx interprets timeout=None as unbounded, matching the default.
        self.client = httpx.AsyncClient(timeout=self.timeout)
        self._client_loop: Optional[asyncio.AbstractEventLoop] = None
        logger.info(
            "OllamaAdapter initialized for model '%s' at '%s'",
            self.model_name,
            self.api_url,
        )

    def _live_client(self) -> Any:
        """Return self.client, replaced when the running event loop changed.

        httpx.AsyncClient binds its connection pool to the first loop that
        uses it, and touching that pool from another loop raises a raw
        RuntimeError. The sync bridges drive each call on a private loop,
        so an adapter used through both invoke and ainvoke crosses loops
        routinely; a real client that has crossed is dropped and rebuilt
        on the running loop (the abandoned client holds only sockets to
        the local server, and its loop may already be closed, so it is
        not closed here). A test double installed on self.client is never
        replaced - only a genuine httpx.AsyncClient is loop-bound.
        """
        loop = asyncio.get_running_loop()
        if (
            self._client_loop is not None
            and self._client_loop is not loop
            and isinstance(self.client, httpx.AsyncClient)
        ):
            self.client = httpx.AsyncClient(timeout=self.timeout)
        self._client_loop = loop
        return self.client

    async def _close_private_client(self) -> None:
        """Close a real client bound to the running private loop.

        The sync bridges run each call on a loop they are about to close;
        a real httpx client left bound to it would be reaped by garbage
        collection with an unclosed-socket warning. Closing it here and
        leaving a fresh unbound client keeps teardown quiet. A test
        double installed on self.client is left alone. A close failure is
        logged, never raised: teardown must not mask the call's outcome.
        """
        if self._client_loop is not asyncio.get_running_loop():
            return
        if not isinstance(self.client, httpx.AsyncClient):
            return
        try:
            await self.client.aclose()
        except Exception as exc:
            logger.warning(
                "closing the private-loop client failed: %s: %s",
                exception_type_name(exc),
                exception_text(exc),
            )
        self.client = httpx.AsyncClient(timeout=self.timeout)
        self._client_loop = None

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter=type(self).__name__,
            model_name=self.model_name,
            provider="ollama",
            adapter_kwargs={"host": self.host, "vision": self.vision},
        )

    def _prepare_payload(
        self, messages: List[Message], stream: bool, **kwargs: Any
    ) -> Dict[str, Any]:
        """Build the JSON payload for the Ollama chat endpoint."""
        self._refuse_images_without_vision(messages)
        # A role="tool" observation is sent as system text: local chat
        # templates do not reliably support a tool role, and the text
        # planners that drive these models teach the system-text shape.
        dict_messages: List[Dict[str, Any]] = []
        for msg in messages:
            entry: Dict[str, Any] = {
                "role": "system" if msg.role == "tool" else msg.role,
                "content": msg.content,
            }
            # The raw HTTP endpoint takes images as base64 strings; the
            # key is attached only when the message carries images, so a
            # text-only conversation sends the pre-vision payload shape.
            if msg.images:
                entry["images"] = [
                    base64.b64encode(image).decode("ascii") for image in msg.images
                ]
            dict_messages.append(entry)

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
                response = await self._live_client().post(self.api_url, json=payload)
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

        async def _bridged() -> Message:
            try:
                return await self.ainvoke(messages, **kwargs)
            finally:
                await self._close_private_client()

        return asyncio.run(_bridged())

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
                async with self._live_client().stream(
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
        """Synchronous generator wrapping astream.

        Drives the async generator on a private event loop, so a caller
        thread that has no event loop of its own can iterate it.
        """

        async def get_chunks():
            async for chunk in self.astream(messages, **kwargs):
                yield chunk

        loop = asyncio.new_event_loop()
        gen = get_chunks()
        try:
            while True:
                try:
                    yield loop.run_until_complete(gen.__anext__())
                except StopAsyncIteration:
                    break
        finally:
            try:
                loop.run_until_complete(gen.aclose())
            except Exception as exc:
                # Teardown still closes the loop; the failure leaves a trace
                # instead of vanishing.
                logger.warning(
                    "closing the stream's async generator failed: %s: %s",
                    exception_type_name(exc),
                    exception_text(exc),
                )
            try:
                loop.run_until_complete(self._close_private_client())
            except Exception as exc:
                logger.warning(
                    "closing the stream's private-loop client failed: %s: %s",
                    exception_type_name(exc),
                    exception_text(exc),
                )
            loop.close()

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
            "vision": self.vision,
        }
