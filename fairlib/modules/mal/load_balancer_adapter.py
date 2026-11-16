# <REVIEWED_APPROVED>
# fairlib/modules/mal/load_balancer_adapter.py
"""The model adapter for a vLLM Load Manager that routes chat requests across GPU nodes.

Each request carries the full chat history in OpenAI-compatible format. The adapter
confirms the model against the manager's supported list on the first call, turns a
ModelRequest into the JSON body of one chat call, and makes that call. ChatModel, which
drives it, does the rest.
"""

import ipaddress
import math
import re
from functools import partial
from typing import (
    Any,
    AsyncIterator,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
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
from fairlib.core.events import FairlibEvent
from fairlib.core.interfaces.model_adapter import AbstractModelAdapter
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exact_str,
    exception_text,
)
from fairlib.core.log import get_logger
from fairlib.core.message import Message, Role, Usage
from fairlib.core.model_events import (
    ModelEvent,
    ModelFinished,
    ModelRequest,
    PreparedRequest,
    TextDelta,
)
from fairlib.core.types import ModelCapabilities, ModelDescription
from fairlib.modules.mal.client_per_loop import (
    ClientPerLoop,
    built_client,
    new_http_client,
)
from fairlib.modules.mal.schema_dialects import (
    OPENAI_STRICT,
    RAW_OUTPUT_CHARS,
    PreparedSchema,
    prepared_schema,
    refused_reply,
    reply_without_added_nulls,
    schema_refusal,
    strict_response_format,
)
from fairlib.modules.mal.usage_mapping import finished_usage, usage_from_openai_json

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


def _retry_after(response: Any) -> Optional[float]:
    """The Retry-After seconds the response headers state, finite and non-negative.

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


def _validated_manager_host(manager_ip: str) -> str:
    """The host an IP address or an RFC 1123 hostname names, without IPv6 brackets.

    Nothing else is accepted (no userinfo, path or port).
    """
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
        return host
    except ValueError:
        pass
    name = manager_ip[:-1] if manager_ip.endswith(".") else manager_ip
    if not _HOSTNAME_RE.fullmatch(name):
        raise ConfigurationError(
            "LoadBalancerAdapter manager_ip must be a hostname or IP address "
            "without a scheme, port, path, or credentials."
        )
    return host


def _validate_port(port: object) -> None:
    """Accept only an int from 1 to 65535; a bool or a str is not a port."""
    if type(port) is not int or not 1 <= port <= 65535:
        raise ConfigurationError(
            "LoadBalancerAdapter port must be an int from 1 to 65535."
        )


def _transport_failure(exc: Any) -> DegradedResponse:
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
    return DegradedResponse.for_kind(
        kind,
        f"Request failed: {text}",
        provider="load_balancer",
        raw_output=text,
    )


def _status_failure(
    status: int, error_msg: str, retry_after: Optional[float] = None
) -> DegradedResponse:
    """The typed failure for an HTTP error status the manager answered with."""
    cause = RuntimeError(bounded(f"Request failed: {error_msg}", RAW_OUTPUT_CHARS))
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


# The per-request bound of the manager reads made outside a call.
_MANAGER_READ_SECONDS = 30.0

# What a call that names none of these sends, each only when declared.
_CALL_DEFAULTS = (("temperature", 0.7), ("max_tokens", 512))


class LoadBalancerAdapter(AbstractModelAdapter):
    """The model adapter for a vLLM load manager service.

    Pass it to ChatModel: ChatModel(LoadBalancerAdapter("10.0.0.5", "my-model"),
    options={"max_tokens": 512}). Constructing it touches no network: the first call
    confirms the manager serves the model. A call goes out in OpenAI-compatible format.
    Replies come back whole, so streaming is not declared. When the
    deployer declares response_schema among the generation_options, a call's schema is
    sent as a strict json_schema response_format in the openai_strict dialect
    (fairlib.modules.mal.schema_dialects), and the nulls strict mode makes the model
    write for unset optional fields are removed from the reply.

    get_health_status and get_supported_models read the manager directly, with no
    breaker in the way, so health can be read while a ChatModel's breaker is open.
    """

    def __init__(
        self,
        manager_ip: str,
        model_name: str,
        port: int = 8123,
        generation_options: Optional[Iterable[str]] = None,
    ):
        """
        Args:
            manager_ip: IP address or hostname of the vLLM load manager.
            model_name: Model identifier, such as mistralai/Mistral-7B-Instruct-v0.3.
            port: Port of the load manager, an int from 1 to 65535.
            generation_options: The provider-neutral generation options the fronted
                server carries. The adapter fronts an arbitrary OpenAI-compatible
                server, so the wirer declares what their backend takes; the default is
                the portable set every such server accepts. response_schema is declared
                only for a backend that takes a strict json_schema response_format.

        Raises:
            ConfigurationError: If manager_ip is not a bare hostname or IP address, if
                port is not an int from 1 to 65535, if generation_options names an
                option outside the provider-neutral vocabulary, or if the adapter
                cannot build its HTTP client (the shared TLS context failing to build
                from a bad SSL_CERT_FILE, say), the cause chained.
        """
        self._egress_host = _validated_manager_host(manager_ip)
        _validate_port(port)
        self.manager_ip = manager_ip
        self.port = port
        self.model_name = model_name
        # Set once the manager has named this model; nothing else is kept of the read.
        self._model_confirmed = False

        # base_url is the manager endpoint every request goes to.
        self.base_url = f"http://{manager_ip}:{port}"
        self._options_declared = generation_options is not None
        try:
            declared = frozenset(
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
            input_media=frozenset(),
            max_context_window=None,
            generation_options=declared,
            tool_results=False,
            # The pooled vLLM servers state no stop-sequence limit.
            max_stop_sequences=None,
            # The manager admits and queues; no client-side bound is declared.
            guaranteed_concurrent_calls=None,
        )
        # ChatModel bounds a call, so the client sets it no deadline of its own.
        self._clients = ClientPerLoop(partial(new_http_client, timeout=None))
        logger.info("Initializing load balancer adapter for model: %s", model_name)
        logger.info("Manager: %s", self.base_url)

    def describe_config(self) -> ModelDescription:
        """The model, the manager's endpoint and any declared options, for audit."""
        kwargs: Dict[str, Any] = {"manager_ip": self.manager_ip, "port": self.port}
        if self._options_declared:
            kwargs["generation_options"] = sorted(self._capabilities.generation_options)
        return ModelDescription(
            adapter=type(self).__name__,
            model_name=self.model_name,
            provider="load_balancer",
            adapter_kwargs=kwargs,
        )

    def network_egress(self) -> Sequence[Tuple[str, int]]:
        """The load manager; the fronted servers are its to reach."""
        return ((self._egress_host, self.port),)

    def estimate_token_count(self, text: str) -> int:
        return len(text) // 4

    async def _manager_get(self, path: str, what: str) -> Dict[str, Any]:
        """GET one of the manager's read endpoints and return its JSON object.

        Each read opens a client of its own, bounded per request.

        Raises:
            DegradedResponse: If the manager cannot be reached, answers an
                error status, or answers with a body that is not a JSON
                object.
            ConfigurationError: If the read's client cannot be built, before
                any request.
        """
        try:
            async with built_client(
                lambda: new_http_client(timeout=_MANAGER_READ_SECONDS)
            ) as client:
                response = await client.get(f"{self.base_url}{path}")
                response.raise_for_status()
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            raise _transport_failure(e) from e
        return _json_dict(response, what)

    async def settle(self) -> None:
        """Confirm the manager serves this model, once.

        A failed read and an unsupported model are not kept, so the next call reads
        again; two first calls at once may both read, which costs only time.

        Raises:
            AdapterError: If the manager does not name the model.
            DegradedResponse: If the load manager cannot be reached.
            ConfigurationError: If the read's client cannot be built.
        """
        if self._model_confirmed:
            return
        supported_models = await self.get_supported_models()
        if self.model_name not in supported_models:
            raise AdapterError(
                f"Model '{self.model_name}' is not in the supported models list. "
                f"Available models: {supported_models}",
                provider="load_balancer",
            )
        self._model_confirmed = True
        logger.info("Model '%s' is supported", self.model_name)

    async def _post_chat(self, client: Any, body: Dict[str, Any]) -> Dict[str, Any]:
        """Post one chat request to the load manager and return its JSON object.

        Raises:
            DegradedResponse: If the request fails or the manager answers an error
                status, a 503 or 429 carrying its Retry-After as retry_after.
        """
        try:
            response = await client.post(f"{self.base_url}/chat", json=body)
        except FairlibError:
            raise
        except Exception as e:
            # A client that cannot send at all (a URL httpx refuses, a client closed
            # or bound to another event loop) fails typed like any other transport
            # failure.
            raise _transport_failure(e) from e
        status = response.status_code
        # 503 means the queue is full or no node is online.
        if status == 503:
            error_msg = _busy_text(response)
            raise DegradedResponse.for_kind(
                DegradedResponse.Kind.SERVER_ERROR,
                f"Service unavailable: {error_msg}",
                provider="load_balancer",
                raw_output=error_msg,
                retry_after=_retry_after(response),
                status_code=503,
            )
        if status >= 400:
            retry_after = _retry_after(response) if status == 429 else None
            raise _status_failure(status, _error_text(response, status), retry_after)
        return _json_dict(response, "chat")

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        """Why the fronted server cannot constrain a reply to schema.

        A balancer whose deployer declared response_schema answers in the
        openai_strict dialect; one that did not answers that it names no dialect.
        """
        if "response_schema" not in self._capabilities.generation_options:
            return super().response_schema_refusal(schema)
        return schema_refusal(schema, OPENAI_STRICT)

    def prepare(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
        """The chat request's JSON body, and the schema its reply is read by.

        request holds the body, in OpenAI-compatible format: the neutral option names
        are this wire's names. strict_schema is the prepared schema reply reading
        removes the added nulls by. stream changes nothing, since a reply comes back
        whole either way.
        """
        messages: List[Dict[str, Any]] = [
            {"role": message.role, "content": message.text}
            for message in request.messages
        ]
        declared = self._capabilities.generation_options
        body: Dict[str, Any] = {"model": self.model_name, "messages": messages}
        body.update(
            (name, default) for name, default in _CALL_DEFAULTS if name in declared
        )
        body.update(request.options)
        strict_schema: Optional[PreparedSchema] = None
        if request.response_schema is not None:
            strict_schema = prepared_schema(request.response_schema, OPENAI_STRICT)
            body["response_format"] = strict_response_format(strict_schema)
        return PreparedRequest(
            {"request": body, "strict_schema": strict_schema},
            tuple(cast(Role, entry["role"]) for entry in messages),
        )

    async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
        """Make the one chat call the payload states: its text whole, then the finish.

        Raises:
            DegradedResponse: On a transport failure or an error status, any transport
                exception chained. MALFORMED_RESPONSE, carrying the
                reply's usage, when the reply is the model's refusal, has no choices,
                or carries a choice or message that is not an object.
        """
        prepared = cast(Dict[str, Any], payload)
        reply, published = await self._reply(prepared)
        if reply.text:
            yield TextDelta(reply.text)
        for event in published:
            yield event
        yield ModelFinished(reply)

    async def _reply(
        self, prepared: Dict[str, Any]
    ) -> Tuple[Message, List[FairlibEvent]]:
        """One whole reply, and the events its reading gave to publish."""
        response = await self._post_chat(self._clients.current(), prepared["request"])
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
        published: List[FairlibEvent] = []
        # Content that is not text is read as the empty text.
        content = reply_without_added_nulls(
            exact_str(raw_content) if exact_isinstance(raw_content, str) else "",
            prepared["strict_schema"],
            "load_balancer",
            published.append,
        )
        return Message.assistant(content, usage=finished_usage(usage)), published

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

    async def get_health_status(self) -> Dict[str, Any]:
        """
        Return the manager's health report for every node.

        Raises:
            DegradedResponse: If the load manager cannot be reached.
            ConfigurationError: If the read's client cannot be built.
        """
        return await self._manager_get("/health", "health")

    async def get_supported_models(self) -> List[str]:
        """
        Return the model identifiers the load manager supports.

        Raises:
            DegradedResponse: If the load manager cannot be reached.
            ConfigurationError: If the read's client cannot be built.
        """
        return _model_list(
            await self._manager_get("/supported_models", "supported models")
        )
