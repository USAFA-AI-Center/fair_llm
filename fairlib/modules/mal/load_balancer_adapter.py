"""Adapter for a vLLM Load Manager that routes chat requests across GPU nodes.

Each request carries the full chat history in OpenAI-compatible format.
The adapter validates the model against the manager's supported list,
optionally sends a warm-up request, and retries once on timeout or 503.
"""

import asyncio
import ipaddress
import math
import re
import time
from typing import (
    Any,
    AsyncIterator,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    cast,
)
from urllib.parse import urlsplit

import requests

from fairlib.core.errors import AdapterError, ConfigurationError, DegradedResponse
from fairlib.core.interfaces.llm import (
    AbstractChatModel,
    ModelCapabilities,
    ModelDescription,
    declares_response_schema,
)
from fairlib.core.limits import (
    bounded,
    clamp_retry_after_seconds,
    exact_isinstance,
    exact_str,
    exception_text,
    limit_float,
)
from fairlib.core.log import get_logger
from fairlib.core.message import Message, Role, Usage
from fairlib.modules.mal.resilience import Resilience
from fairlib.modules.mal.schema_dialects import (
    OPENAI_STRICT,
    RAW_OUTPUT_CHARS,
    prepared_schema,
    refused_reply,
    reply_without_added_nulls,
    schema_refusal,
    strict_response_format,
)
from fairlib.modules.mal.usage_mapping import usage_from_openai_json

logger = get_logger(__name__)


def _json_dict(response: Any, what: str) -> Dict[str, Any]:
    """The load manager's JSON body as a dict, or a typed malformed-response signal.

    A reverse proxy in front of the manager can answer with HTML, an empty
    body, or a bare JSON list or scalar; none of those may cross the MAL as
    an untyped error.
    """
    try:
        data = response.json()
    except Exception as exc:
        raise DegradedResponse.for_kind(
            DegradedResponse.Kind.MALFORMED_RESPONSE,
            f"The load manager's {what} response is not JSON: {exception_text(exc)}",
            provider="load_balancer",
        ) from exc
    if not exact_isinstance(data, dict):
        raise DegradedResponse.for_kind(
            DegradedResponse.Kind.MALFORMED_RESPONSE,
            f"The load manager's {what} response is not a JSON object.",
            provider="load_balancer",
        )
    return data


def _reply_message(body: Dict[str, Any], usage: Optional[Usage]) -> Dict[str, Any]:
    """The message object of a chat body's first choice, read by exact type.

    A body with no choice, a choices entry that is not a list, a first
    choice that is not an object, and a message that is present but not an
    object are malformed; a missing or null message reads as the empty
    message.
    The failure carries usage, the record the body reports, so a reply the
    server counted is charged even though it cannot be read, and the body,
    cut to RAW_OUTPUT_CHARS.

    Raises:
        DegradedResponse: MALFORMED_RESPONSE, as above.
    """
    choices = body.get("choices")
    # Length and the first item are read through the base list, so a list
    # subclass cannot lie about either.
    if not exact_isinstance(choices, list) or list.__len__(choices) == 0:
        problem = "no choices"
    else:
        choice = list.__getitem__(choices, 0)
        if exact_isinstance(choice, dict):
            message = choice.get("message")
            if message is None:
                return {}
            if exact_isinstance(message, dict):
                return message
        problem = "a choice the adapter cannot read"
    raise DegradedResponse.for_kind(
        DegradedResponse.Kind.MALFORMED_RESPONSE,
        f"Load balancer returned a response with {problem}.",
        provider="load_balancer",
        raw_output=bounded(str(body), RAW_OUTPUT_CHARS),
        usage=usage,
    )


def _model_list(data: Dict[str, Any]) -> List[str]:
    """The supported_models entry of a manager body as a list of names."""
    models = data.get("supported_models", [])
    if not exact_isinstance(models, list):
        raise DegradedResponse.for_kind(
            DegradedResponse.Kind.MALFORMED_RESPONSE,
            "The load manager's supported_models entry is not a list.",
            provider="load_balancer",
        )
    return [exact_str(name) for name in models]


# The provider-neutral generation options an OpenAI-compatible server
# accepts in practice; a deployment that takes more is declared by the
# wirer through the constructor.
_DEFAULT_GENERATION_OPTIONS = frozenset({"max_tokens", "temperature", "top_p"})
# Underscore labels and one trailing-dot FQDN are accepted; they cannot
# smuggle credentials or a path past the checks above.
_HOSTNAME_RE = re.compile(
    r"^(?=.{1,253}$)(?![_-])[A-Za-z0-9_-]{1,63}(?<![_-])"
    r"(?:\.(?![_-])[A-Za-z0-9_-]{1,63}(?<![_-]))*$"
)


def _parse_retry_after(response: Any) -> Optional[float]:
    """Finite Retry-After seconds from response headers.

    Returns None when absent or non-numeric/non-finite; a negative header
    clamps to 0.0.
    """
    try:
        headers = getattr(response, "headers", None)
        if headers is None:
            return None
        raw = headers.get("Retry-After")
        if raw is None:
            return None
        value = float(raw)
    except (AttributeError, TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return max(value, 0.0)


def _capped_retry_after(response: Any, timeout: Optional[float]) -> Optional[float]:
    """Finite Retry-After seconds, bounded by MAL cap or the request timeout."""
    value = _parse_retry_after(response)
    if value is None:
        return None
    cap = limit_float("limits", "mal", "max_retry_after_seconds")
    # Cap>0 shortens back-off; otherwise the adapter's own timeout is the
    # wall-clock bound so a hostile header cannot sleep forever or OverflowError.
    if cap > 0:
        return clamp_retry_after_seconds(value, cap)
    bound = timeout if timeout is not None and timeout > 0 else 60.0
    return min(value, bound)


def _retry_delay(response: Any, default: float, timeout: Optional[float]) -> float:
    """Sleep delay from Retry-After: capped header value, or default when absent."""
    value = _capped_retry_after(response, timeout)
    return default if value is None else value


def _validate_manager_host(manager_ip: str) -> None:
    """Accept only an IP address or an RFC 1123 hostname (no userinfo/path/port)."""
    if type(manager_ip) is not str or any(char.isspace() for char in manager_ip):
        raise ConfigurationError(
            "LoadBalancerAdapter manager_ip must be a hostname or IP address."
        )
    # Bare IPv6 must be bracketed so urlsplit does not treat ':' as a port.
    if ":" in manager_ip and not (
        manager_ip.startswith("[") and manager_ip.endswith("]")
    ):
        try:
            ipaddress.ip_address(manager_ip)
        except ValueError:
            pass
        else:
            raise ConfigurationError(
                "LoadBalancerAdapter manager_ip IPv6 literals must be wrapped "
                "in brackets, for example '[::1]'."
            )
    try:
        endpoint = urlsplit(f"//{manager_ip}")
        explicit_port = endpoint.port
        hostname = endpoint.hostname
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            "LoadBalancerAdapter manager_ip must be a hostname or IP address."
        ) from exc
    if (
        not hostname
        or endpoint.username is not None
        or endpoint.password is not None
        or explicit_port is not None
        or endpoint.path
        or endpoint.query
        or endpoint.fragment
    ):
        raise ConfigurationError(
            "LoadBalancerAdapter manager_ip must be a hostname or IP address "
            "without a scheme, port, path, or credentials."
        )
    host = (
        manager_ip[1:-1]
        if manager_ip.startswith("[") and manager_ip.endswith("]")
        else manager_ip
    )
    try:
        ipaddress.ip_address(host)
        return
    except ValueError:
        pass
    name = manager_ip[:-1] if manager_ip.endswith(".") else manager_ip
    if not _HOSTNAME_RE.fullmatch(name):
        raise ConfigurationError(
            "LoadBalancerAdapter manager_ip must be a hostname or IP address "
            "without a scheme, port, path, or credentials."
        )


class LoadBalancerAdapter(AbstractChatModel):
    """Adapter for a vLLM load manager service.

    Forwards chat requests in OpenAI-compatible format, with model
    validation, optional pre-loading, and a single retry on transient
    failures. When the deployer declares response_schema among the
    generation_options, a call's schema is sent as a strict json_schema
    response_format in the openai_strict dialect
    (fairlib.modules.mal.schema_dialects), and the nulls strict mode makes
    the model write for unset optional fields are removed from the reply.
    """

    def __init__(
        self,
        manager_ip: str,
        model: Optional[str] = None,
        port: int = 8123,
        timeout: Optional[float] = None,
        verbose: bool = True,
        preload_model: bool = True,
        generation_options: Optional[Iterable[str]] = None,
        options: Optional[Dict[str, Any]] = None,
        model_name: Optional[str] = None,
        **kwargs,
    ):
        """
        Args:
            manager_ip: IP address of the vLLM load manager.
            model: Model identifier, such as mistralai/Mistral-7B-Instruct-v0.3.
                Exactly one of model or model_name must be set.
            port: Port of the load manager.
            timeout: Per-attempt request timeout in seconds; None means no
                deadline. With the single retry, one invoke can take up to
                2x timeout plus a short back-off sleep.
            verbose: Whether to log status messages.
            preload_model: Whether to send a warm-up request at construction.
            generation_options: The provider-neutral generation options the
                fronted server carries. The adapter fronts an arbitrary
                OpenAI-compatible server, so the wirer declares what their
                backend takes; the default is the portable set every such
                server accepts. response_schema is declared only for a
                backend that takes a strict json_schema response_format.
            options: Generation defaults under the neutral names; merged into
                the keyword defaults before the unsupported-option check.
            model_name: Shared spelling of model; exactly one of the two.
            **kwargs: Default generation parameters such as temperature and
                max_tokens.

        Raises:
            ConfigurationError: If timeout is zero, negative, NaN, or
                non-numeric, if both or neither of model/model_name are set,
                or if generation_options names an option outside the
                provider-neutral vocabulary.
        """
        if model is not None and model_name is None:
            resolved_model = model
        elif model_name is not None and model is None:
            resolved_model = model_name
        else:
            raise ConfigurationError(
                "LoadBalancerAdapter requires exactly one of 'model' or 'model_name'."
            )

        _validate_manager_host(manager_ip)
        self.manager_ip = manager_ip
        self.port = port
        self.model = resolved_model
        self.timeout = Resilience.normalize_timeout(timeout)
        self.verbose = verbose

        self.base_url = f"http://{manager_ip}:{port}"
        try:
            self.generation_options = frozenset(
                _DEFAULT_GENERATION_OPTIONS
                if generation_options is None
                else generation_options
            )
        except Exception as exc:
            raise ConfigurationError(
                "LoadBalancerAdapter generation_options must be iterable."
            ) from exc
        # The record is built once here, so a declaration the record refuses
        # is a wiring error at construction rather than on every call.
        # Replies come back whole from the pooled servers, so streaming is
        # not declared; the model name belongs to describe_config.
        self._capabilities = ModelCapabilities(
            streaming=False,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=self.generation_options,
            tool_results=False,
            # The pooled vLLM servers state no stop-sequence limit.
            max_stop_sequences=None,
            # The manager admits and queues; no client-side bound is declared.
            guaranteed_concurrent_calls=None,
        )

        if options is not None:
            options = self._checked_persisted_options(options)
            overlap = sorted(set(options) & set(kwargs))
            if overlap:
                raise ConfigurationError(
                    "LoadBalancerAdapter options cannot also be set as "
                    f"keywords: {', '.join(map(repr, overlap))}."
                )
            kwargs = {**options, **kwargs}

        unsupported = sorted(set(kwargs) - self.generation_options)
        if unsupported:
            raise ConfigurationError(
                f"Unsupported LoadBalancerAdapter option(s): "
                f"{', '.join(map(repr, unsupported))}."
            )
        # A keyword default is a generation default like an options entry, so
        # it is held to the same option rule (stop shape and count).
        self._checked_persisted_options(kwargs)
        self.default_gen_kwargs = {}
        for name, default in (("temperature", 0.7), ("max_tokens", 512)):
            if name in self.generation_options:
                self.default_gen_kwargs[name] = kwargs.pop(name, default)
        self.default_gen_kwargs.update(kwargs)

        if self.verbose:
            logger.info("Initializing load balancer adapter for model: %s", self.model)
            logger.info("Manager: %s", self.base_url)

        self._validate_model()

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
            if key in self.generation_options
        }
        return ModelDescription(
            adapter=type(self).__name__,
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
        Check that the requested model is in the manager's supported list.

        Raises:
            AdapterError: If the model is not supported.
            DegradedResponse: If the load manager cannot be reached.
        """
        try:
            response = requests.get(f"{self.base_url}/supported_models", timeout=30)
            response.raise_for_status()

            data = _json_dict(response, "supported models")
            supported_models = _model_list(data)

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
        """Send a one-token request so a node loads the model ahead of real traffic."""
        if self.verbose:
            logger.info("Pre-loading model '%s' on a node...", self.model)

        dummy_messages = [{"role": "user", "content": "Hello"}]
        probe_kwargs: Dict[str, Any] = (
            {"max_tokens": 1} if "max_tokens" in self.generation_options else {}
        )

        try:
            self._send_chat_request(
                dummy_messages,
                **self._merged_option_layers(self.default_gen_kwargs, probe_kwargs),
            )
            if self.verbose:
                logger.info("Model '%s' is loaded and ready", self.model)
        except Exception as e:
            if self.verbose:
                logger.warning("Pre-load request failed: %s", exception_text(e))
                logger.warning("The model will be loaded on the first actual request.")

    def _send_chat_request(
        self, messages: List[Dict[str, Any]], retry: bool = True, **kwargs
    ) -> Dict[str, Any]:
        """
        Send a chat request to the load manager, retrying once on transient failure.

        Args:
            messages: Message dicts in OpenAI format.
            retry: Whether to retry on transient failures.
            **kwargs: The request's generation parameters, the construction
                defaults already merged in (_merged_option_layers).

        Returns:
            The parsed JSON response.

        Raises:
            DegradedResponse: If the request fails after any retry.
        """
        gen_kwargs = dict(kwargs)
        # The model and the messages are the adapter's, never a call's: a
        # per-call "model" would bypass the manager's supported-models check
        # and desync the trace from the model that served the run.
        gen_kwargs.pop("model", None)
        gen_kwargs.pop("messages", None)

        payload = {"model": self.model, "messages": messages, **gen_kwargs}

        for attempt in range(2 if retry else 1):
            try:
                response = requests.post(
                    f"{self.base_url}/chat", json=payload, timeout=self.timeout
                )

                # 503 means the queue is full or no node is online.
                if response.status_code == 503:
                    # The manager sends a JSON body, but a reverse proxy may
                    # answer with HTML, an empty body, or a bare JSON scalar;
                    # none of those change the classification.
                    try:
                        error_body = response.json().get(
                            "error", "No online nodes available"
                        )
                    except (ValueError, AttributeError):
                        error_body = response.text or "No online nodes available"
                    # The body is the manager's (or a proxy's) and may be any
                    # JSON value of any size: it is rendered exactly and cut.
                    error_msg = bounded(error_body, RAW_OUTPUT_CHARS)
                    # One capped parse feeds both sleep and DegradedResponse.retry_after.
                    reported = _capped_retry_after(response, self.timeout)
                    delay = 5.0 if reported is None else reported
                    if attempt == 0 and retry:
                        logger.warning(
                            "Queue full or no nodes available: %s", error_msg
                        )
                        logger.warning("Retrying in %s seconds...", delay)
                        time.sleep(delay)
                        continue
                    raise DegradedResponse.for_kind(
                        DegradedResponse.Kind.SERVER_ERROR,
                        f"Service unavailable after retry: {error_msg}",
                        provider="load_balancer",
                        raw_output=error_msg,
                        retry_after=reported,
                        status_code=503,
                    )

                response.raise_for_status()
                return _json_dict(response, "chat")

            except requests.exceptions.Timeout as e:
                if attempt == 0 and retry:
                    logger.warning("Request timed out after %ss", self.timeout)
                    logger.warning("Retrying once...")
                    continue
                raise DegradedResponse.for_kind(
                    DegradedResponse.Kind.TIMEOUT,
                    f"Request timed out after {self.timeout}s (after retry)",
                    provider="load_balancer",
                    raw_output=exception_text(e),
                ) from e

            except requests.exceptions.RequestException as e:
                response = e.response
                status = getattr(response, "status_code", None)
                if response is not None:
                    try:
                        error_data = response.json()
                        # The body is the provider's; render whatever it put
                        # under "error" as an exact str.
                        error_msg = exact_str(
                            error_data.get("error", exception_text(e))
                        )
                    except Exception:
                        error_msg = exception_text(e)
                else:
                    error_msg = exception_text(e)
                error_msg = bounded(error_msg, RAW_OUTPUT_CHARS)

                status_code = int(status) if exact_isinstance(status, int) else None
                transient = (
                    status_code is None
                    or status_code == 429
                    or (status_code is not None and status_code >= 500)
                )
                if attempt == 0 and retry and transient:
                    delay = _retry_delay(response, 2.0, self.timeout)
                    logger.warning("Request failed: %s", error_msg)
                    logger.warning("Retrying in %s seconds...", delay)
                    time.sleep(delay)
                    continue
                suffix = " after retry" if attempt else ""
                exc = RuntimeError(
                    bounded(f"Request failed{suffix}: {error_msg}", RAW_OUTPUT_CHARS)
                )
                raise DegradedResponse.classify(
                    exc, provider="load_balancer", status_code=status
                ) from exc

        raise DegradedResponse.for_kind(
            DegradedResponse.Kind.UNKNOWN,
            "Unexpected error in load balancer request loop",
            provider="load_balancer",
        )

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        """Why the fronted server cannot constrain a reply to schema.

        A balancer whose deployer declared response_schema answers in the
        openai_strict dialect; one that did not answers that it does not
        declare it.
        """
        if not declares_response_schema(self):
            return super().response_schema_refusal(schema)
        return schema_refusal(schema, OPENAI_STRICT)

    def _messages_to_api_format(self, messages: List[Message]) -> List[Dict[str, Any]]:
        """Convert Message objects to OpenAI-compatible message dicts, in order.

        The role contract is checked first: the balancer declares no
        tool_results, so a tool turn is refused, never remapped.
        """
        self._checked_messages(messages)
        self._refuse_images_without_vision(messages)
        api_messages = []
        for msg in messages:
            api_msg = {"role": msg.role, "content": msg.content}
            if msg.name:
                api_msg["name"] = msg.name
            api_messages.append(api_msg)
        return api_messages

    def invoke(self, messages: List[Message], **kwargs) -> Message:
        """
        Send a chat request synchronously and return the assistant reply.

        Args:
            messages: Conversation history.
            **kwargs: Generation parameters overriding the defaults.

        Returns:
            The assistant's response as a Message.

        Raises:
            DegradedResponse: on transport failure or retry exhaustion; any
                request exception is chained. MALFORMED_RESPONSE, carrying
                the reply's usage, when the reply is the model's refusal,
                has no choices, or carries a choice or message that is not
                an object.
        """
        self._enforce_model_capability()
        kwargs = self._checked_call_options(kwargs)
        schema = self._call_response_schema(kwargs)
        # The construction defaults under the call's options, a call's stop
        # sequences added to the construction ones; refused before any event.
        gen_kwargs = self._merged_option_layers(self.default_gen_kwargs, kwargs)
        prepared = None
        if schema is not None:
            prepared = prepared_schema(schema, OPENAI_STRICT)
            gen_kwargs["response_format"] = strict_response_format(prepared)
        api_messages = self._messages_to_api_format(messages)

        # The per-attempt requests timeout is the wall-clock bound, so one
        # call can take up to 2x timeout plus back-off. _send_chat_request
        # raises DegradedResponse for every failure mode.
        with self._invocation(messages) as call:
            # Each name is passed as read; _emit_request refuses one outside
            # the Role vocabulary at run time.
            self._emit_request(
                messages,
                [cast(Role, str(entry["role"])) for entry in api_messages],
                response_schema=schema,
            )
            response = self._send_chat_request(api_messages, **gen_kwargs)

            # The usage is read once: a reply the server counted is charged
            # whether it is answered, refused, or carries no choice.
            usage = usage_from_openai_json(response)
            assistant_message = _reply_message(response, usage)
            refused = refused_reply(
                assistant_message.get("refusal"), "load_balancer", usage=usage
            )
            if refused is not None:
                raise refused
            raw_content = assistant_message.get("content", "")
            # Content that is not text is read as the empty text.
            content = reply_without_added_nulls(
                exact_str(raw_content) if exact_isinstance(raw_content, str) else "",
                prepared,
                "load_balancer",
                self._emit_event,
            )
            return call.completed(
                Message(
                    role="assistant",
                    content=content,
                    usage=usage,
                )
            )

    async def ainvoke(self, messages: List[Message], **kwargs) -> Message:
        """Run invoke in a background thread; the one request emits one event there."""
        return await asyncio.to_thread(self.invoke, messages, **kwargs)

    def stream(self, messages: List[Message], **kwargs) -> Iterator[Message]:
        """Yield the complete response as one Message carrying its usage; the manager does not stream."""
        yield self.invoke(messages, **kwargs)

    async def astream(
        self, messages: List[Message], **kwargs
    ) -> AsyncIterator[Message]:
        """Yield the complete response as one Message carrying its usage; the manager does not stream."""
        result = await self.ainvoke(messages, **kwargs)
        yield result

    def control_token_texts(self) -> frozenset[str]:
        """An empty set: the balancer cannot know its nodes' vocabulary.

        It posts OpenAI-format messages to a remote manager whose nodes
        apply their chat template on the server side, so control-token text
        in a message is not neutralized on this route; that server-side
        template is the residual the threat model names.
        """
        return frozenset()

    def get_model_capabilities(self) -> ModelCapabilities:
        """Return the record built at construction.

        guaranteed_concurrent_calls is None: the load manager admits and
        queues requests, and the adapter declares no client-side bound.
        """
        return self._capabilities

    def get_health_status(self) -> Dict[str, Any]:
        """
        Return the manager's health report for every node.

        Raises:
            DegradedResponse: If the load manager cannot be reached.
        """
        try:
            response = requests.get(f"{self.base_url}/health", timeout=30)
            response.raise_for_status()
            return _json_dict(response, "health")
        except requests.exceptions.RequestException as e:
            raise DegradedResponse.classify(e, provider="load_balancer") from e

    def get_supported_models(self) -> List[str]:
        """
        Return the model identifiers the load manager supports.

        Raises:
            DegradedResponse: If the load manager cannot be reached.
        """
        try:
            response = requests.get(f"{self.base_url}/supported_models", timeout=30)
            response.raise_for_status()
            data = _json_dict(response, "supported models")
            return _model_list(data)
        except requests.exceptions.RequestException as e:
            raise DegradedResponse.classify(e, provider="load_balancer") from e
