# fairlib.modules.mal/load_balancer_adapter.py

"""
load_balancer_adapter.py

A Model Abstraction Layer (MAL) adapter for connecting to a vLLM Load Manager.
This adapter routes chat requests to a distributed vLLM backend that handles
model loading and load balancing across multiple GPU nodes.

Features:
- Sends full chat history with each request (OpenAI-compatible format)
- Validates model against supported models endpoint on initialization
- Sends a dummy request to pre-load the model on initialization
- Retries once on timeout or queue full errors with informative logging
"""

import asyncio
import logging
import time

import requests
from typing import List, Dict, Any, Iterator, AsyncIterator, Optional

from fairlib.core.errors import AdapterError, DegradedResponse
from fairlib.core.interfaces.llm import AbstractChatModel, ModelDescription
from fairlib.core.message import Message
from fairlib.modules.mal.resilience import Resilience

logger = logging.getLogger(__name__)

_EXPORT_GEN_KWARGS = frozenset(
    {"temperature", "max_tokens", "max_new_tokens", "top_p", "do_sample"}
)


class LoadBalancerAdapter(AbstractChatModel):
    """
    Adapter for vLLM Load Manager that distributes chat requests across GPU nodes.

    This adapter connects to a vLLM load manager service and forwards chat requests
    in OpenAI-compatible format. It handles model validation, pre-loading, and
    automatic retry on transient failures.
    """

    def __init__(
        self,
        manager_ip: str,
        model: str,
        port: int = 8123,
        timeout: Optional[float] = None,
        verbose: bool = True,
        preload_model: bool = True,
        **kwargs,
    ):
        """
        Initialize the load balancer adapter.

        Args:
            manager_ip: IP address of the vLLM load manager
            model: Model identifier (e.g., "mistralai/Mistral-7B-Instruct-v0.3")
            port: Port of the load manager (default: 8123)
            timeout: Per-attempt request timeout in seconds. Defaults to
                None, which means no deadline; pass a positive number of
                seconds to opt in. With the retry-once policy the
                worst-case wall time for one invoke is 2x timeout plus a
                short back-off sleep.
            verbose: Whether to print status messages (default: True)
            preload_model: Whether to send a dummy request to load the model (default: True)
            **kwargs: Additional generation parameters (temperature, max_tokens, etc.)

        Raises:
            ConfigurationError: If timeout is zero, negative, NaN, or
                non-numeric. None is valid and means no deadline.
        """
        self.manager_ip = manager_ip
        self.port = port
        self.model = model
        self.timeout = Resilience.normalize_timeout(timeout)
        self.verbose = verbose

        self.base_url = f"http://{manager_ip}:{port}"

        # Default generation parameters
        self.default_gen_kwargs = {
            "temperature": kwargs.pop("temperature", 0.7),
            "max_tokens": kwargs.pop("max_tokens", 512),
        }
        self.default_gen_kwargs.update(kwargs)

        if self.verbose:
            logger.info("Initializing load balancer adapter for model: %s", self.model)
            logger.info("Manager: %s", self.base_url)

        # Validate that the model is supported
        self._validate_model()

        # Pre-load the model by sending a dummy request
        if preload_model:
            self._preload_model()

    def describe_config(self) -> ModelDescription:
        """Export the active backend model and connection endpoint for audit.

        describe_config reports the load-balancer pool endpoint (manager_ip and
        port) plus whitelisted generation kwargs, not arbitrary constructor leftovers.
        """
        gen_kwargs = {
            key: value
            for key, value in self.default_gen_kwargs.items()
            if key in _EXPORT_GEN_KWARGS
        }
        return ModelDescription(
            adapter="LoadBalancerAdapter",
            model_name=self.model,
            provider="load_balancer",
            adapter_kwargs={
                "manager_ip": self.manager_ip,
                "port": self.port,
                **gen_kwargs,
            },
        )

    def _validate_model(self) -> None:
        """
        Check that the requested model is in the supported models list.

        Raises:
            AdapterError: If the model is not supported
            DegradedResponse: If unable to connect to the load manager
        """
        try:
            response = requests.get(f"{self.base_url}/supported_models", timeout=30)
            response.raise_for_status()

            data = response.json()
            supported_models = data.get("supported_models", [])

            if self.model not in supported_models:
                raise AdapterError(
                    f"Model '{self.model}' is not in the supported models list. "
                    f"Available models: {supported_models}",
                    provider="load_balancer",
                )

            if self.verbose:
                logger.info("Model '%s' is supported", self.model)

        except requests.exceptions.RequestException as e:
            raise DegradedResponse.classify(e, provider="load_balancer") from e

    def _preload_model(self) -> None:
        """
        Send a dummy request to trigger model loading on a node.
        This ensures the model is ready for subsequent requests.
        """
        if self.verbose:
            logger.info("Pre-loading model '%s' on a node...", self.model)

        dummy_messages = [{"role": "user", "content": "Hello"}]

        try:
            self._send_chat_request(dummy_messages, max_tokens=1)
            if self.verbose:
                logger.info("Model '%s' is loaded and ready", self.model)
        except Exception as e:
            if self.verbose:
                logger.warning("Pre-load request failed: %s", e)
                logger.warning("The model will be loaded on the first actual request.")

    def _send_chat_request(
        self, messages: List[Dict[str, Any]], retry: bool = True, **kwargs
    ) -> Dict[str, Any]:
        """
        Send a chat request to the load manager with retry logic.

        Args:
            messages: List of message dictionaries in OpenAI format
            retry: Whether to retry on transient failures (default: True)
            **kwargs: Additional generation parameters

        Returns:
            The parsed JSON response from the API

        Raises:
            DegradedResponse: If the request fails after retries, carrying
                the classification and recovery policy for the failure.
        """
        gen_kwargs = {**self.default_gen_kwargs, **kwargs}

        payload = {"model": self.model, "messages": messages, **gen_kwargs}

        for attempt in range(2 if retry else 1):
            try:
                response = requests.post(
                    f"{self.base_url}/chat", json=payload, timeout=self.timeout
                )

                # Check for queue full or temporary errors (503)
                if response.status_code == 503:
                    # The body is JSON from the load manager in the normal
                    # case, but a reverse proxy answering 503 may return
                    # HTML or an empty body - never let the parse failure
                    # change the classification of a plainly retryable 503.
                    # AttributeError covers a valid-JSON-non-object body
                    # (a proxy returning a bare string/number), where
                    # .json() succeeds but .get() does not exist.
                    try:
                        error_msg = response.json().get(
                            "error", "No online nodes available"
                        )
                    except (ValueError, AttributeError):
                        error_msg = response.text or "No online nodes available"
                    if attempt == 0 and retry:
                        logger.warning(
                            "Queue full or no nodes available: %s", error_msg
                        )
                        logger.warning("Retrying in 5 seconds...")
                        time.sleep(5)
                        continue
                    # The kind is already known - build the signal directly
                    # with the real error body and any server-provided
                    # back-off instead of round-tripping through prose.
                    retry_after = response.headers.get("Retry-After")
                    try:
                        retry_after = float(retry_after) if retry_after else None
                    except (TypeError, ValueError):
                        retry_after = None
                    raise DegradedResponse.for_kind(
                        DegradedResponse.Kind.SERVER_ERROR,
                        f"Service unavailable after retry: {error_msg}",
                        provider="load_balancer",
                        raw_output=error_msg,
                        retry_after=retry_after,
                        status_code=503,
                    )

                response.raise_for_status()
                return response.json()

            except requests.exceptions.Timeout as e:
                if attempt == 0 and retry:
                    logger.warning("Request timed out after %ss", self.timeout)
                    logger.warning("Retrying once...")
                    continue
                # The kind is already known - no prose round-trip.
                raise DegradedResponse.for_kind(
                    DegradedResponse.Kind.TIMEOUT,
                    f"Request timed out after {self.timeout}s (after retry)",
                    provider="load_balancer",
                    raw_output=str(e),
                ) from e

            except requests.exceptions.RequestException as e:
                # Check if it's a response error we can parse
                status = getattr(getattr(e, "response", None), "status_code", None)
                if hasattr(e, "response") and e.response is not None:
                    try:
                        error_data = e.response.json()
                        error_msg = error_data.get("error", str(e))
                    except (ValueError, AttributeError):
                        error_msg = str(e)
                else:
                    error_msg = str(e)

                if attempt == 0 and retry:
                    logger.warning("Request failed: %s", error_msg)
                    logger.warning("Retrying once...")
                    time.sleep(2)
                    continue
                exc = RuntimeError(f"Request failed after retry: {error_msg}")
                raise DegradedResponse.classify(
                    exc, provider="load_balancer", status_code=status
                ) from exc

        raise DegradedResponse.for_kind(
            DegradedResponse.Kind.UNKNOWN,
            "Unexpected error in load balancer request loop",
            provider="load_balancer",
        )

    def _messages_to_api_format(self, messages: List[Message]) -> List[Dict[str, Any]]:
        """
        Convert Message objects to OpenAI-compatible API format.

        Args:
            messages: List of Message objects

        Returns:
            List of dictionaries with role and content keys
        """
        api_messages = []
        for msg in messages:
            # Native tool-result normalization, mirroring the OpenAI adapter:
            # this fronts an OpenAI-compatible endpoint (often a local vLLM
            # instruct model). A keyed role="tool" result passes through; an
            # UNKEYED one degrades to the system-text observation shape, and
            # tool_call_id is emitted only on a role="tool" message.
            if msg.role == "tool" and not msg.tool_call_id:
                api_messages.append({"role": "system", "content": msg.content})
                continue
            api_msg = {"role": msg.role, "content": msg.content}
            if msg.role == "tool" and msg.tool_call_id:
                api_msg["tool_call_id"] = msg.tool_call_id
            if msg.name:
                api_msg["name"] = msg.name
            api_messages.append(api_msg)
        return api_messages

    def invoke(self, messages: List[Message], **kwargs) -> Message:
        """
        Synchronously send a chat request and get a response.

        Args:
            messages: List of Message objects representing the conversation history
            **kwargs: Additional generation parameters (temperature, max_tokens, etc.)

        Returns:
            A Message object containing the assistant's response

        Raises:
            DegradedResponse: on transport failure, retry exhaustion, or a
                response with no choices. A subclass of AdapterError carrying
                the classification and recovery policy; the original request
                exception, when there is one, is chained via __cause__.
        """
        api_messages = self._messages_to_api_format(messages)

        # The per-attempt requests timeout inside _send_chat_request is the
        # real wall-clock bound; the retry-once policy means a
        # worst case of 2x timeout plus back-off, which is the documented
        # budget for this adapter. _send_chat_request raises
        # DegradedResponse for every failure mode, so no translation is
        # needed here.
        response = self._send_chat_request(api_messages, **kwargs)

        choices = response.get("choices", [])
        if not choices:
            raise DegradedResponse.for_kind(
                DegradedResponse.Kind.MALFORMED_RESPONSE,
                "Load balancer returned a response with no choices.",
                provider="load_balancer",
                raw_output=str(response),
            )

        assistant_message = choices[0].get("message", {})
        content = assistant_message.get("content", "")
        return Message(role="assistant", content=content)

    async def ainvoke(self, messages: List[Message], **kwargs) -> Message:
        """
        Asynchronously send a chat request and get a response.
        Uses a background thread for the HTTP request.

        Args:
            messages: List of Message objects representing the conversation history
            **kwargs: Additional generation parameters

        Returns:
            A Message object containing the assistant's response
        """
        return await asyncio.to_thread(self.invoke, messages, **kwargs)

    def stream(self, messages: List[Message], **kwargs) -> Iterator[Message]:
        """
        Streaming is not supported by the load manager.
        Falls back to returning the full response as a single message.

        Args:
            messages: List of Message objects
            **kwargs: Additional generation parameters

        Yields:
            A single Message object with the complete response
        """
        # Load manager doesn't expose streaming - return full response
        yield self.invoke(messages, **kwargs)

    async def astream(
        self, messages: List[Message], **kwargs
    ) -> AsyncIterator[Message]:
        """
        Async streaming fallback - returns full response.

        Args:
            messages: List of Message objects
            **kwargs: Additional generation parameters

        Yields:
            A single Message object with the complete response
        """
        result = await self.ainvoke(messages, **kwargs)
        yield result

    def get_model_capabilities(self) -> Dict[str, Any]:
        """
        Return the capabilities of this adapter.

        Returns:
            Dictionary describing supported features
        """
        return {
            "function_calling": False,
            "streaming": False,
            "tool_calling": False,
            "distributed": True,
            "model": self.model,
        }

    def get_health_status(self) -> Dict[str, Any]:
        """
        Get the health status of all nodes in the cluster.

        Returns:
            Dictionary with node status information

        Raises:
            DegradedResponse: If unable to connect to the load manager
        """
        try:
            response = requests.get(f"{self.base_url}/health", timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            raise DegradedResponse.classify(e, provider="load_balancer") from e

    def get_supported_models(self) -> List[str]:
        """
        Get the list of models supported by the load manager.

        Returns:
            List of supported model identifiers

        Raises:
            DegradedResponse: If unable to connect to the load manager
        """
        try:
            response = requests.get(f"{self.base_url}/supported_models", timeout=30)
            response.raise_for_status()
            data = response.json()
            return data.get("supported_models", [])
        except requests.exceptions.RequestException as e:
            raise DegradedResponse.classify(e, provider="load_balancer") from e
