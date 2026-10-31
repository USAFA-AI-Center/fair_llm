# <NOT_REVIEWED>
"""Adapter for a vLLM Load Manager that routes chat requests across GPU nodes.

Each request carries the full chat history in OpenAI-compatible format.
The adapter validates the model against the manager's supported list,
optionally sends a warm-up request, and sends a request once more only when
the manager did not process it. Every call entry runs one async path over
httpx under the MAL resilience guard, bounded as a whole by the adapter's
timeout.
"""

import asyncio
import ipaddress
import math
import re
from typing import (
    Any,
    AsyncContextManager,
    AsyncIterator,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    Optional,
    cast,
)
from urllib.parse import urlsplit

import httpx

from fairlib.core.errors import (
    AdapterError,
    ConfigurationError,
    DegradedResponse,
    FairlibError,
)
from fairlib.core.interfaces.llm import AbstractChatModel, declares_response_schema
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
from fairlib.core.types import ModelCapabilities, ModelDescription
from fairlib.modules.mal._sync_bridge import (
    LoopBoundClient,
    back_off,
    built_client,
    call_client,
    run_sync,
    tls_context,
    uncapped_limits,
)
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


def _validate_port(port: object) -> None:
    """Accept only an int from 1 to 65535; a bool or a str is not a port."""
    if type(port) is not int or not 1 <= port <= 65535:
        raise ConfigurationError(
            "LoadBalancerAdapter port must be an int from 1 to 65535."
        )


def _transport_failure(exc: Any, after_retry: bool = False) -> DegradedResponse:
    """The typed failure for an httpx error raised before any reply arrived.

    Timeouts are TIMEOUT and a connection that failed, or closed before the
    reply, is CONNECTION; httpx names some of those in ways the generic
    classifier cannot read, so they are mapped here. Any other httpx error
    is classified from its status and name.
    """
    text = bounded(exception_text(exc), RAW_OUTPUT_CHARS)
    if exact_isinstance(exc, httpx.TimeoutException):
        kind = DegradedResponse.Kind.TIMEOUT
    elif exact_isinstance(exc, (httpx.NetworkError, httpx.RemoteProtocolError)):
        kind = DegradedResponse.Kind.CONNECTION
    else:
        return DegradedResponse.classify(exc, provider="load_balancer")
    suffix = " after retry" if after_retry else ""
    return DegradedResponse.for_kind(
        kind,
        f"Request failed{suffix}: {text}",
        provider="load_balancer",
        raw_output=text,
    )


def _status_failure(
    status: int,
    error_msg: str,
    after_retry: bool,
    retry_after: Optional[float] = None,
) -> DegradedResponse:
    """The typed failure for an HTTP error status the manager answered with."""
    suffix = " after retry" if after_retry else ""
    cause = RuntimeError(
        bounded(f"Request failed{suffix}: {error_msg}", RAW_OUTPUT_CHARS)
    )
    failure = DegradedResponse.classify(
        cause, provider="load_balancer", status_code=status
    )
    if retry_after is not None:
        failure.retry_after = retry_after
    return failure


def _error_text(response: Any, status: int) -> str:
    """The error entry of a failed response's JSON body, rendered exactly and cut."""
    try:
        error_data = response.json()
        # The body is the provider's; render whatever it put under
        # "error" as an exact str.
        error_msg = exact_str(error_data.get("error", f"HTTP {status}"))
    except Exception:
        error_msg = f"HTTP {status}"
    return bounded(error_msg, RAW_OUTPUT_CHARS)


def _busy_text(response: Any) -> str:
    """The manager's reason for a 503, rendered exactly and cut.

    The manager sends a JSON body, but a reverse proxy may answer with
    HTML, an empty body, or a bare JSON scalar; none of those change the
    classification.
    """
    try:
        error_body = response.json().get("error", "No online nodes available")
    except Exception:
        # A body the parser cannot read, however it fails (a JSON nesting
        # deeper than it recurses included), reads as its text.
        error_body = response.text or "No online nodes available"
    return bounded(error_body, RAW_OUTPUT_CHARS)


def _fits(
    delay: float, deadline: Optional[float], loop: asyncio.AbstractEventLoop
) -> bool:
    """Whether a back-off of delay seconds ends before the call's deadline."""
    return deadline is None or loop.time() + delay < deadline


class _PreparedCall(NamedTuple):
    """One call's request, built and checked before anything is sent."""

    api_messages: List[Dict[str, Any]]
    gen_kwargs: Dict[str, Any]
    schema: Optional[Mapping[str, Any]]
    prepared: Any


# The per-request bound of the manager reads made outside a call.
_MANAGER_READ_SECONDS = 30.0


class LoadBalancerAdapter(AbstractChatModel):
    """Adapter for a vLLM load manager service.

    Forwards chat requests in OpenAI-compatible format, with model
    validation, optional pre-loading, and one retry of a request the
    manager did not process (never sent, or answered 503 or 429). invoke,
    ainvoke, stream and astream all run one async call path over httpx
    under the MAL resilience guard, so the timeout bounds
    the whole call on every entry, a cancelled async call closes its
    request, the circuit breaker sees every call, and concurrent calls are
    not limited by a thread pool or a connection pool. When the deployer
    declares response_schema among the generation_options, a call's schema
    is sent as a strict json_schema response_format in the openai_strict
    dialect (fairlib.modules.mal.schema_dialects), and the nulls strict
    mode makes the model write for unset optional fields are removed from
    the reply.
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
            port: Port of the load manager, an int from 1 to 65535.
            timeout: The whole call's budget in seconds - every attempt,
                back-off and wait, on invoke, ainvoke, stream and astream;
                None means no client deadline. Construction and
                get_health_status keep a 30 s per-request bound.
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
                non-numeric, if port is not an int from 1 to 65535, if both
                or neither of model/model_name are set, or if
                generation_options names an option outside the
                provider-neutral vocabulary, or if the adapter cannot build
                its HTTP client (the shared TLS context failing to build from
                a bad SSL_CERT_FILE, say), the cause chained.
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
        _validate_port(port)
        self.manager_ip = manager_ip
        self.port = port
        self.model = resolved_model
        self._resilience = Resilience(
            provider="load_balancer", timeout=timeout, emit=self._emit_event
        )
        self.verbose = verbose

        # base_url is the manager endpoint the egress declaration reads.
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

        # The shared client of the async entries; a synchronous call uses a
        # client of its own (call_client).
        self.client = built_client(self._new_client)
        self._client_binding = LoopBoundClient(
            lambda: self.client, self._store_client, self._new_client
        )

        if self.verbose:
            logger.info("Initializing load balancer adapter for model: %s", self.model)
            logger.info("Manager: %s", self.base_url)

        self._validate_model()

        if preload_model:
            self._preload_model()

    @property
    def timeout(self) -> Optional[float]:
        """The whole call's budget in seconds, or None for no client deadline.

        It is the resilience guard's deadline, so a value set after
        construction is the deadline of every later call.
        """
        return self._resilience.timeout

    @timeout.setter
    def timeout(self, value: Optional[float]) -> None:
        self._resilience.timeout = Resilience.normalize_timeout(value)

    def _new_client(self) -> Any:
        """A new async httpx client for chat calls: no connection cap, the shared TLS context."""
        return httpx.AsyncClient(
            timeout=self.timeout, limits=uncapped_limits(), verify=tls_context()
        )

    def _store_client(self, client: Any) -> None:
        """Install client as the shared client of the async entries."""
        self.client = client

    def _live_client(self) -> AsyncContextManager[Any]:
        """self.client for one call on the running loop, held for the call's length.

        A real client bound to another event loop is replaced first, and
        the one it replaces is closed on its own loop (LoopBoundClient).
        """
        return self._client_binding.lease()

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

    def _manager_get(self, path: str, what: str) -> Dict[str, Any]:
        """GET one of the manager's read endpoints and return its JSON object.

        These reads run outside any call (at construction and for health),
        often from inside async code, so they use a synchronous client
        bounded per request rather than the event loop.

        Raises:
            DegradedResponse: If the manager cannot be reached, answers an
                error status, or answers with a body that is not a JSON
                object.
            ConfigurationError: If the read's client cannot be built, before
                any request.
        """
        try:
            with built_client(
                lambda: httpx.Client(
                    timeout=_MANAGER_READ_SECONDS,
                    limits=uncapped_limits(),
                    verify=tls_context(),
                )
            ) as client:
                response = client.get(f"{self.base_url}{path}")
                response.raise_for_status()
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            raise _transport_failure(e) from e
        return _json_dict(response, what)

    def _validate_model(self) -> None:
        """
        Check that the requested model is in the manager's supported list.

        Raises:
            AdapterError: If the model is not supported.
            DegradedResponse: If the load manager cannot be reached.
        """
        supported_models = _model_list(
            self._manager_get("/supported_models", "supported models")
        )
        if self.model not in supported_models:
            raise AdapterError(
                f"Model '{self.model}' is not in the supported models list. "
                f"Available models: {supported_models}",
                provider="load_balancer",
            )

        if self.verbose:
            logger.info("Model '%s' is supported", self.model)

    def _preload_model(self) -> None:
        """Send a one-token request so a node loads the model ahead of real traffic."""
        if self.verbose:
            logger.info("Pre-loading model '%s' on a node...", self.model)

        dummy_messages = [{"role": "user", "content": "Hello"}]
        probe_kwargs: Dict[str, Any] = (
            {"max_tokens": 1} if "max_tokens" in self.generation_options else {}
        )
        gen_kwargs = self._merged_option_layers(self.default_gen_kwargs, probe_kwargs)

        async def _warm_up() -> None:
            async with call_client(self.client, self._new_client) as client:
                send = self._post_chat(client, dummy_messages, **gen_kwargs)
                if self.timeout is None:
                    await send
                else:
                    await asyncio.wait_for(send, self.timeout)

        try:
            run_sync(_warm_up)
            if self.verbose:
                logger.info("Model '%s' is loaded and ready", self.model)
        except Exception as e:
            if self.verbose:
                logger.warning("Pre-load request failed: %s", exception_text(e))
                logger.warning("The model will be loaded on the first actual request.")

    def _log_retry(self, error_msg: Optional[str], delay: float) -> None:
        """Log one retry: a warning when verbose, debug otherwise."""
        log = logger.warning if self.verbose else logger.debug
        log("Request failed: %s", error_msg)
        log("Retrying in %s seconds...", delay)

    async def _post_chat(
        self,
        client: Any,
        messages: List[Dict[str, Any]],
        retry: bool = True,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Post a chat request to the load manager, retrying it once when it was not processed.

        A request is sent again only when it never reached the manager (a
        refused connection after a fixed 2 s, a connect timeout at once) or
        the manager answered that it did not take it (503 after its
        Retry-After or 5 s, 429 after its Retry-After or 2 s). Every other
        failure is final, because the work may have run: a read timeout, a
        write failure, a connection dropped after the request was sent, and
        any other error status. The whole exchange - every attempt and back-off - stays within the
        adapter's timeout: each attempt's transport timeout is what remains
        of it, and a back-off that would end past it is not waited; the
        call ends with the failure it would have retried, carrying
        retry_after. A 503 or 429 that ends the call carries its
        Retry-After as retry_after, on either attempt.

        Args:
            client: The async httpx client (or an installed test double).
            messages: Message dicts in OpenAI format.
            retry: Whether to retry a request the manager did not process.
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
        url = f"{self.base_url}/chat"
        loop = asyncio.get_running_loop()
        timeout = self.timeout
        deadline = None if timeout is None else loop.time() + timeout
        attempts = 2 if retry else 1

        for attempt in range(attempts):
            final = attempt == attempts - 1
            remaining = None if deadline is None else deadline - loop.time()
            if remaining is not None and remaining <= 0:
                raise DegradedResponse.for_kind(
                    DegradedResponse.Kind.TIMEOUT,
                    f"Request timed out after {timeout}s",
                    provider="load_balancer",
                )
            try:
                response = await client.post(url, json=payload, timeout=remaining)
            except (httpx.ConnectError, httpx.ConnectTimeout) as e:
                # The request never reached the manager, so sending it again
                # cannot run the work twice. A refused connection carries no
                # Retry-After, so it waits a fixed delay.
                failure = _transport_failure(e, after_retry=attempt > 0)
                delay = 2.0 if exact_isinstance(e, httpx.ConnectError) else 0.0
                if not final and _fits(delay, deadline, loop):
                    self._log_retry(failure.raw_output, delay)
                    await back_off(delay)
                    continue
                raise failure from e
            except httpx.HTTPError as e:
                # Sent, or failed in a way that may have been: the manager may
                # have run the work, so the failure is final.
                raise _transport_failure(e, after_retry=attempt > 0) from e
            except FairlibError:
                raise
            except Exception as e:
                # A client that cannot send at all (a URL httpx refuses, a
                # client closed or bound to another event loop) fails typed
                # and final, like any other transport failure.
                raise _transport_failure(e, after_retry=attempt > 0) from e

            status = response.status_code
            # 503 means the queue is full or no node is online: the manager
            # did not take the request, so it is sent once more.
            if status == 503:
                error_msg = _busy_text(response)
                # One capped parse feeds both the back-off and
                # DegradedResponse.retry_after.
                reported = _capped_retry_after(response, timeout)
                delay = 5.0 if reported is None else reported
                if not final:
                    if _fits(delay, deadline, loop):
                        self._log_retry(error_msg, delay)
                        await back_off(delay)
                        continue
                    reported = delay
                suffix = " after retry" if attempt else ""
                raise DegradedResponse.for_kind(
                    DegradedResponse.Kind.SERVER_ERROR,
                    f"Service unavailable{suffix}: {error_msg}",
                    provider="load_balancer",
                    raw_output=error_msg,
                    retry_after=reported,
                    status_code=503,
                )

            if status >= 400:
                error_msg = _error_text(response, status)
                # 429 is the manager refusing the request; every other error
                # status (500, 502, 504 included) may follow work that ran.
                if status == 429 and not final:
                    delay = _retry_delay(response, 2.0, timeout)
                    if _fits(delay, deadline, loop):
                        self._log_retry(error_msg, delay)
                        await back_off(delay)
                        continue
                    raise _status_failure(status, error_msg, False, delay)
                retry_after = (
                    _capped_retry_after(response, timeout) if status == 429 else None
                )
                raise _status_failure(status, error_msg, attempt > 0, retry_after)

            return _json_dict(response, "chat")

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

    def _prepared_call(
        self, messages: List[Message], kwargs: Dict[str, Any]
    ) -> _PreparedCall:
        """Check a call and build its request; refused before any event or request."""
        self._enforce_model_capability()
        kwargs = self._checked_call_options(kwargs)
        schema = self._call_response_schema(kwargs)
        # The construction defaults under the call's options, a call's stop
        # sequences added to the construction ones.
        gen_kwargs = self._merged_option_layers(self.default_gen_kwargs, kwargs)
        prepared = None
        if schema is not None:
            prepared = prepared_schema(schema, OPENAI_STRICT)
            gen_kwargs["response_format"] = strict_response_format(prepared)
        api_messages = self._messages_to_api_format(messages)
        return _PreparedCall(api_messages, gen_kwargs, schema, prepared)

    async def _ainvoke_impl(
        self,
        messages: List[Message],
        call: _PreparedCall,
        client: Any,
        operation: str,
    ) -> Message:
        """Run one chat call on the given client under the resilience guard."""
        async with self._invocation(messages) as invocation:
            # Each name is passed as read; _emit_request refuses one outside
            # the Role vocabulary at run time.
            self._emit_request(
                messages,
                [cast(Role, str(entry["role"])) for entry in call.api_messages],
                response_schema=call.schema,
            )

            async def _send() -> Dict[str, Any]:
                return await self._post_chat(
                    client, call.api_messages, **call.gen_kwargs
                )

            response = await self._resilience.invoke_async(_send, operation=operation)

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
                call.prepared,
                "load_balancer",
                self._emit_event,
            )
            return invocation.completed(
                Message(
                    role="assistant",
                    content=content,
                    usage=usage,
                )
            )

    def invoke(self, messages: List[Message], **kwargs) -> Message:
        """
        Send a chat request and return the assistant reply.

        The call runs the async path through run_sync, so it also works
        from a thread with a running event loop (a notebook cell), on a
        client of its own for the length of the call.

        Args:
            messages: Conversation history.
            **kwargs: Generation parameters overriding the defaults.

        Returns:
            The assistant's response as a Message.

        Raises:
            DegradedResponse: on transport failure, retry exhaustion, or
                the timeout; any transport exception is chained.
                MALFORMED_RESPONSE, carrying the reply's usage, when the
                reply is the model's refusal, has no choices, or carries a
                choice or message that is not an object.
            ConfigurationError: before any request, when the adapter cannot
                build its HTTP client (the shared TLS context failing on a
                bad SSL_CERT_FILE, say), the raw error chained.
        """
        call = self._prepared_call(messages, kwargs)

        async def _bridged() -> Message:
            async with call_client(self.client, self._new_client) as client:
                return await self._ainvoke_impl(messages, call, client, "invoke")

        return run_sync(_bridged)

    async def ainvoke(self, messages: List[Message], **kwargs) -> Message:
        """Send a chat request on the running loop; see invoke.

        A cancelled call closes its request and is not charged.
        """
        call = self._prepared_call(messages, kwargs)
        async with self._live_client() as client:
            return await self._ainvoke_impl(messages, call, client, "ainvoke")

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
        queues requests, and the adapter's clients carry no connection cap.
        """
        return self._capabilities

    def get_health_status(self) -> Dict[str, Any]:
        """
        Return the manager's health report for every node.

        Raises:
            DegradedResponse: If the load manager cannot be reached.
            ConfigurationError: If the read's client cannot be built.
        """
        return self._manager_get("/health", "health")

    def get_supported_models(self) -> List[str]:
        """
        Return the model identifiers the load manager supports.

        Raises:
            DegradedResponse: If the load manager cannot be reached.
            ConfigurationError: If the read's client cannot be built.
        """
        return _model_list(self._manager_get("/supported_models", "supported models"))
