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
from fairlib.core.limits import (
    exact_isinstance,
    exception_text,
    exception_type_name,
    optional_float,
    optional_int,
    optional_str,
)
from fairlib.core.log import get_logger
from fairlib.core.message import DoneReason, Message, Usage
from fairlib.modules.mal.resilience import Resilience

logger = get_logger(__name__)

try:
    import httpx

    HTTPX_INSTALLED = True
except ImportError:
    HTTPX_INSTALLED = False


# Ollama's done_reason strings, mapped to the normalized fairlib sentinel.
# "length" is the context/output truncation signal a caller branches on
# without matching provider text; anything unmapped rides through as OTHER
# with the raw string preserved on the Usage record.
_OLLAMA_DONE_REASONS = {
    "stop": DoneReason.STOP,
    "length": DoneReason.LENGTH,
}


def _usage_from_response(response_data: Any) -> Optional[Usage]:
    """Map an Ollama chat response's usage fields to a Usage, or None.

    Ollama reports prompt_eval_count / eval_count / total_duration
    (nanoseconds) / done_reason / model at the top level of the JSON
    body. The body is untrusted provider output, so each field is kept
    only when it already is the type its slot expects and dropped to None
    otherwise; a malformed field never crashes the call. A response that
    carries no usable field yields None rather than a record of all-None
    fields, so an absent usage block reads as absent.
    """
    if not exact_isinstance(response_data, dict):
        return None
    prompt_tokens = optional_int(response_data.get("prompt_eval_count"))
    completion_tokens = optional_int(response_data.get("eval_count"))
    total_duration = optional_float(response_data.get("total_duration"))
    model = optional_str(response_data.get("model"))
    raw_done = optional_str(response_data.get("done_reason"))
    if all(
        value is None
        for value in (
            prompt_tokens,
            completion_tokens,
            total_duration,
            model,
            raw_done,
        )
    ):
        return None
    done_reason: Optional[DoneReason] = None
    if raw_done is not None:
        done_reason = _OLLAMA_DONE_REASONS.get(raw_done, DoneReason.OTHER)
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        # Ollama reports nanoseconds; the record carries milliseconds.
        total_duration_ms=total_duration / 1e6 if total_duration is not None else None,
        model=model,
        done_reason=done_reason,
        raw_done_reason=raw_done,
    )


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
        RuntimeError. A direct async caller that hops loops (one
        asyncio.run per call, say) would otherwise hit that; a real
        client that has crossed is dropped and rebuilt on the running
        loop (the abandoned client holds only sockets to the local
        server, and its loop may already be closed, so it is not closed
        here). A test double installed on self.client is never replaced -
        only a genuine httpx.AsyncClient is loop-bound. The sync bridges
        do not use this path: each call there runs on a per-call
        ephemeral client, so the bridges never mutate this state.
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

    async def _ainvoke_impl(
        self, messages: List[Message], client: Any, **kwargs: Any
    ) -> Message:
        """Run one chat call on the given client, resilience included."""

        async def _call() -> Message:
            payload = self._prepare_payload(messages, stream=False, **kwargs)
            try:
                response = await client.post(self.api_url, json=payload)
                response.raise_for_status()
                response_data = response.json()
                assistant_message = response_data.get("message", {})
                return Message(
                    role=assistant_message.get("role", "assistant"),
                    content=assistant_message.get("content", "").strip(),
                    usage=_usage_from_response(response_data),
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

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Make one asynchronous call to the Ollama chat endpoint.

        Raises:
            DegradedResponse: on connection failure, transport timeout, or
                a non-2xx response; the original exception is chained.
        """
        self._enforce_model_capability()
        return await self._ainvoke_impl(messages, self._live_client(), **kwargs)

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """Synchronous wrapper around the async call, on a private loop.

        The call runs on a per-call ephemeral client closed on the same
        loop before that loop is torn down, so the bridge never mutates
        or closes adapter client state and one adapter instance is safe
        for concurrent sync calls across threads. A test double installed
        on the client attribute is passed through instead, and never
        closed; a genuine httpx client installed there belongs to the
        async path and is not consulted here.
        """
        self._enforce_model_capability()

        async def _bridged() -> Message:
            if not isinstance(self.client, httpx.AsyncClient):
                return await self._ainvoke_impl(messages, self.client, **kwargs)
            client = httpx.AsyncClient(timeout=self.timeout)
            try:
                return await self._ainvoke_impl(messages, client, **kwargs)
            finally:
                # A close failure is logged, never raised: teardown must
                # not mask the call's outcome.
                try:
                    await client.aclose()
                except Exception as exc:
                    logger.warning(
                        "closing the per-call client failed: %s: %s",
                        exception_type_name(exc),
                        exception_text(exc),
                    )

        return asyncio.run(_bridged())

    async def _astream_impl(
        self, messages: List[Message], client: Any, **kwargs: Any
    ) -> AsyncIterator[Message]:
        """Stream one chat call on the given client, resilience included."""

        async def _call() -> AsyncIterator[Message]:
            payload = self._prepare_payload(messages, stream=True, **kwargs)
            try:
                async with client.stream(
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

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        """
        Stream chunks of the model's response asynchronously.

        Streamed chunks carry no usage record; the provider's usage block
        is surfaced on the one-shot reply from ainvoke and invoke.

        Raises:
            DegradedResponse: on connection failure, transport timeout, or
                a non-2xx response, rather than yielding an error chunk.
        """
        self._enforce_model_capability()
        async for msg in self._astream_impl(messages, self._live_client(), **kwargs):
            yield msg

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        """Synchronous generator wrapping the async stream.

        Drives the async generator on a private event loop, so a caller
        thread that has no event loop of its own can iterate it. As in
        invoke, the call runs on a per-call ephemeral client (a test
        double installed on the client attribute is passed through and
        left open), so the bridge never mutates adapter client state and
        one adapter instance is safe for concurrent sync calls across
        threads. As in astream, the streamed chunks carry no usage record.
        """
        self._enforce_model_capability()
        ephemeral = isinstance(self.client, httpx.AsyncClient)
        client = httpx.AsyncClient(timeout=self.timeout) if ephemeral else self.client

        async def get_chunks():
            async for chunk in self._astream_impl(messages, client, **kwargs):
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
            if ephemeral:
                # A close failure is logged, never raised: teardown must
                # not mask the call's outcome.
                try:
                    loop.run_until_complete(client.aclose())
                except Exception as exc:
                    logger.warning(
                        "closing the stream's per-call client failed: %s: %s",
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
