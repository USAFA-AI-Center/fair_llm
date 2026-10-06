"""Adapter for local models served by Ollama.

Requires a running Ollama instance (for example, ollama run llama3) and
the httpx library.
"""

import asyncio
import base64
import json
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Tuple,
    cast,
)
from urllib.parse import urlsplit, urlunsplit

from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.llm import (
    AbstractChatModel,
    ModelCapabilities,
    ModelDescription,
)
from fairlib.core.json_utils import plain_data
from fairlib.core.limits import exact_str, exception_text, exception_type_name
from fairlib.core.log import get_logger
from fairlib.core.message import Message, Role, Usage
from fairlib.modules.mal.resilience import Resilience
from fairlib.modules.mal.schema_dialects import (
    GRAMMAR,
    prepared_schema,
    schema_refusal,
)
from fairlib.modules.mal.usage_mapping import usage_from_ollama_json

logger = get_logger(__name__)

if TYPE_CHECKING:
    import httpx

    HTTPX_INSTALLED = True
else:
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


def _ollama_options(options: Dict[str, Any]) -> Dict[str, Any]:
    """Map the shared generation option names onto Ollama's.

    max_tokens is the provider-neutral output budget every adapter accepts;
    Ollama calls it num_predict. The option rule refuses a mapping that
    carries both, so at most one is present; the caller aliases each layer
    (construction options, call options) before merging them so a later
    layer's budget is never outranked by an earlier layer's provider name.
    """
    mapped = dict(options)
    if "max_tokens" in mapped:
        mapped["num_predict"] = mapped.pop("max_tokens")
    stop = mapped.get("stop")
    if type(stop) is str:
        # The endpoint takes a list; a single stop string is its one entry.
        mapped["stop"] = [stop]
    return mapped


def _malformed(what: str, usage: Optional[Usage] = None) -> DegradedResponse:
    """The typed failure for a body or stream line the adapter cannot read.

    usage is what the body reports, so a reply the server counted is
    charged even though its content cannot be read.
    """
    return DegradedResponse.for_kind(
        DegradedResponse.Kind.MALFORMED_RESPONSE,
        f"the Ollama server answered with a {what} the adapter cannot read",
        provider="ollama",
        usage=usage,
    )


def _reply_content(body: object, what: str, usage: Optional[Usage] = None) -> str:
    """The message content of a chat reply or stream line, read by exact type.

    A body that is not a JSON object, a message that is present but not an
    object, and content that is present but not a str are malformed; a
    missing message or content reads as empty text. usage is the record
    the body reports, carried by the failure of a body that reports one.

    Raises:
        DegradedResponse: MALFORMED_RESPONSE for an unreadable body.
    """
    if type(body) is not dict:
        raise _malformed(what)
    message = body.get("message")
    if message is None:
        return ""
    if type(message) is not dict:
        raise _malformed(what, usage)
    content = message.get("content", "")
    if type(content) is not str:
        raise _malformed(what, usage)
    return content


# The template text that renders a tool-role turn and the assistant's tool
# calls. A template that renders the tool turn alone drops the call it answers.
_TOOL_TURN_TEMPLATE_SIGNALS = ('.Role "tool"', ".ToolCalls")


def _declares_tool_results(show: Dict[str, Any]) -> bool:
    """Whether an /api/show reply states that the model renders a paired tool turn.

    Three signals are required: the capabilities list names "tools", and the
    template text renders both a tool-role turn and the assistant's tool
    calls. A reply that does not state a list of capabilities and a template
    string reads as False. The template is searched, never rendered or logged.
    """
    capabilities = show.get("capabilities")
    template = show.get("template")
    if type(capabilities) is not list or type(template) is not str:
        return False
    if not any(type(name) is str and name == "tools" for name in capabilities):
        return False
    return all(signal in template for signal in _TOOL_TURN_TEMPLATE_SIGNALS)


# The characters every control-token text measured on Ollama models holds:
# a request whose neutralized text holds neither can spell none of them.
_TRIGGER_CHARACTERS = ("<", "[")

# Set when a vocabulary read in this process holds a text with neither
# trigger character; from then on the trigger is unsound here, and every
# adapter's first request reads the vocabulary. Read and set by the adapter
# only.
_VOCABULARY_TRIGGER_UNSOUND = False

# The token types of a GGUF vocabulary: a control token, and a token the
# model's author added.
_CONTROL_TOKEN_TYPE = 3
_ADDED_TOKEN_TYPE = 4


def _could_spell_a_control_token(messages: List[Message]) -> bool:
    """Whether any message's content holds a character every vocabulary text holds.

    Content is the only text of a request without a tool turn that the
    payload carries (it carries no name or tool_call_id, and images are
    bytes). A request that carries a tool call is a tool turn, which reads
    the vocabulary whatever its text (_carries_tool_turn), and the
    neutralizer then reads every string of its tool calls
    (_neutral_messages), so the scan never decides for a tool call.
    Content is read as its exact text (exact_str), so a str subclass that
    answers containment for itself cannot keep the scan quiet.
    """
    for message in messages:
        content = exact_str(message.content)
        if any(character in content for character in _TRIGGER_CHARACTERS):
            return True
    return False


def _show_vocabulary(show: Dict[str, Any]) -> Optional[frozenset[str]]:
    """The control-token texts a verbose /api/show reply names; None without token arrays.

    The model's control tokens (token type 3), always; its added tokens
    (type 4, whitespace-only ones aside) that the reply's template names;
    and every added token when the server formats the model with a built-in
    renderer: the modelfile names a RENDERER, or the template names no
    control token, so it cannot be the formatter (a pass-through such as
    {{ .Prompt }}).
    """
    info = show.get("model_info")
    if type(info) is not dict:
        return None
    tokens = info.get("tokenizer.ggml.tokens")
    types = info.get("tokenizer.ggml.token_type")
    if type(tokens) is not list or type(types) is not list or len(tokens) != len(types):
        return None
    template = show.get("template")
    template = template if type(template) is str else ""
    modelfile = show.get("modelfile")
    modelfile = modelfile if type(modelfile) is str else ""
    control: set[str] = set()
    added: set[str] = set()
    for text, kind in zip(tokens, types):
        if type(text) is not str or not text.strip() or type(kind) is not int:
            continue
        if kind == _CONTROL_TOKEN_TYPE:
            control.add(text)
        elif kind == _ADDED_TOKEN_TYPE:
            added.add(text)
    renderer = any(line.startswith("RENDERER ") for line in modelfile.splitlines())
    if renderer or not any(text in template for text in control):
        return frozenset(control | added)
    return frozenset(control | {text for text in added if text in template})


def _settled_show(response: Any) -> Tuple[frozenset[str], bool]:
    """Parse a verbose /api/show reply: the vocabulary and the tool-turn record.

    Run off the event loop: the reply is megabytes of JSON.

    Raises:
        DegradedResponse: MALFORMED_RESPONSE when the body is not a JSON
            object or carries no tokenizer arrays (or arrays of unequal
            length).
    """
    try:
        data = response.json()
    except ValueError:
        data = None
    if type(data) is not dict:
        raise DegradedResponse.for_kind(
            DegradedResponse.Kind.MALFORMED_RESPONSE,
            "the Ollama server answered /api/show with a body that is "
            "not a JSON object",
            provider="ollama",
        )
    vocabulary = _show_vocabulary(data)
    if vocabulary is None:
        raise DegradedResponse.for_kind(
            DegradedResponse.Kind.MALFORMED_RESPONSE,
            "the Ollama server answered /api/show without the model's tokenizer "
            "arrays (tokenizer.ggml.tokens and tokenizer.ggml.token_type), so the "
            "control-token text in a request cannot be made inert",
            provider="ollama",
        )
    return vocabulary, _declares_tool_results(data)


def _carries_tool_turn(messages: List[Message]) -> bool:
    """Whether a request carries a role "tool" message or an assistant's tool_calls."""
    return any(
        m.role == "tool" or (m.role == "assistant" and m.tool_calls) for m in messages
    )


def _uncapped_limits() -> Any:
    """httpx connection limits with no cap, for every client the adapter builds.

    httpx's default pool holds 100 connections, so the 101st concurrent
    call would wait for a free one; the adapter declares no client-side
    bound (guaranteed_concurrent_calls None), so its clients carry none.
    """
    return httpx.Limits(max_connections=None, max_keepalive_connections=None)


class OllamaAdapter(AbstractChatModel):
    """Chat adapter for an Ollama server's /api/chat endpoint.

    Supports single-shot and streaming calls, both sync and async. A call's
    response_schema is sent as the request's top-level format field, in the
    grammar schema dialect (fairlib.modules.mal.schema_dialects), and the
    server constrains the reply to it; every other option is sent under
    options.
    """

    # Ollama's own context size and output budget.
    provider_option_names = frozenset({"num_ctx", "num_predict"})
    provider_option_aliases = MappingProxyType({"num_predict": "max_tokens"})

    def __init__(
        self,
        model_name: str = "llama3",
        host: str = "http://localhost:11434",
        timeout: Optional[float] = None,
        vision: bool = False,
        options: Optional[Dict[str, Any]] = None,
        capture_rendered_prompt: bool = False,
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
            options: Ollama generation options sent with every call (for
                example num_predict or temperature); a call's own kwargs
                override them key by key. Expressible in settings.yml like
                every other adapter kwarg.
            capture_rendered_prompt: When True and a bus is bound, each call
                first asks the server for the prompt its template renders
                (a render-only request that runs no inference) and publishes
                that text on ModelRequestEvent.rendered. Off by default: the
                text carries tool output and user data to every subscriber
                and into any trace export; this flag is the one opt-in.

        Raises:
            ImportError: If httpx is not installed.
            ConfigurationError: If timeout is zero, negative, NaN, or
                non-numeric, or capture_rendered_prompt is not a bool.
        """
        if not HTTPX_INSTALLED:
            from fairlib.core.optional_deps import missing_extra_error

            missing_extra_error(
                install="pip install httpx",
                purpose="OllamaAdapter",
                package="httpx",
            )
        self._init_capture_rendered_prompt(capture_rendered_prompt)
        # Cleared when the server answers a render request without the text.
        self._server_renders = True
        # None until the first request that needs the server's verbose
        # /api/show reply reads it; then whether the served template renders
        # a paired tool turn, and the model's control-token texts.
        self._tool_results: Optional[bool] = None
        self._vocabulary: Optional[frozenset[str]] = None
        self.model_name = model_name
        self.vision = bool(vision)
        self.options = self._checked_persisted_options(options or {})
        self.host = _parse_ollama_host(host)
        self.api_url = f"{self.host}/api/chat"
        self.show_url = f"{self.host}/api/show"
        self._resilience = Resilience(
            provider="ollama", timeout=timeout, emit=self._emit_event
        )
        self.timeout = self._resilience.timeout
        # httpx interprets timeout=None as unbounded, matching the default.
        self.client = httpx.AsyncClient(timeout=self.timeout, limits=_uncapped_limits())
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
            self.client = httpx.AsyncClient(
                timeout=self.timeout, limits=_uncapped_limits()
            )
        self._client_loop = loop
        return self.client

    def describe_config(self) -> ModelDescription:
        adapter_kwargs: Dict[str, Any] = {
            "host": self.host,
            "vision": self.vision,
            "options": dict(self.options),
        }
        adapter_kwargs.update(self._capture_rendered_prompt_kwargs())
        return ModelDescription(
            adapter=type(self).__name__,
            model_name=self.model_name,
            provider="ollama",
            adapter_kwargs=adapter_kwargs,
        )

    def _payload_options(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """The generation options a payload carries, refused when JSON cannot encode them.

        Each layer is aliased before the merge, so a call's max_tokens
        outranks a construction-time num_predict (a call naming both is
        refused by the option rule before this runs), and a call's stop
        sequences add to the construction ones.

        Raises:
            ConfigurationError: When a value cannot be serialized as JSON;
                the body goes to the endpoint as JSON, so this is a wiring
                error the caller fixes, not a raw error out of the transport.
        """
        options = self._merged_option_layers(
            _ollama_options(self.options), _ollama_options(kwargs)
        )
        try:
            json.dumps(options)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(
                "generation options must be JSON-serializable for the Ollama "
                f"endpoint: {exception_text(exc)}"
            ) from exc
        return options

    def control_token_texts(self) -> frozenset[str]:
        """The served model's control-token texts, as its verbose /api/show reply names them.

        See _show_vocabulary for the rule.

        Raises:
            ConfigurationError: Before the vocabulary is read: it is read
                from the server's /api/show on the first request that needs
                it, never guessed.
        """
        if self._vocabulary is None:
            raise ConfigurationError(
                "OllamaAdapter has not read its control-token vocabulary yet: it is "
                "read from the server's /api/show on the first request that needs it."
            )
        return self._vocabulary

    async def _settle_record(self, messages: List[Message], client: Any) -> None:
        """Settle what a request is checked and neutralized against, reading /api/show when needed.

        The verbose /api/show reply settles both the tool-turn record and the
        control-token vocabulary, and is read once per adapter. A request
        that carries a tool turn, or whose message content holds < or [
        (text that could spell a vocabulary entry), reads it before its
        payload is built; once read, every request is neutralized. A request
        with neither never reads it and never fails because of it, unless a
        vocabulary read in this process held a text with neither character,
        which makes every adapter's first request read.

        Raises:
            DegradedResponse: When a request needs the read and the read
                fails.
        """
        if self._vocabulary is not None:
            return
        if (
            _carries_tool_turn(messages)
            or _VOCABULARY_TRIGGER_UNSOUND
            or _could_spell_a_control_token(messages)
        ):
            await self._read_show(client)

    async def _read_show(self, client: Any) -> None:
        """Read the server's verbose /api/show reply for this model once.

        The reply settles whether the served model renders a paired tool
        turn (see _declares_tool_results) and its control-token vocabulary
        (see _show_vocabulary); both are cached for the adapter's life. The
        read runs inside the call it precedes, under the adapter's deadline
        and circuit breaker, so an open breaker sends nothing, and the reply
        is parsed off the event loop. A failed read is not cached: the next
        request that needs it reads again.

        Raises:
            DegradedResponse: When the transport fails (the server cannot
                be reached, times out, or breaks the exchange), the server
                answers with a non-2xx status, or it answers with a body that
                is not a JSON object or carries no tokenizer arrays
                (MALFORMED_RESPONSE).
        """
        global _VOCABULARY_TRIGGER_UNSOUND
        if self._vocabulary is not None:
            return

        async def _show() -> Tuple[frozenset[str], bool]:
            try:
                response = await client.post(
                    self.show_url, json={"model": self.model_name, "verbose": True}
                )
                response.raise_for_status()
            except httpx.HTTPError as e:
                raise DegradedResponse.classify(e, provider="ollama") from e
            return await asyncio.to_thread(_settled_show, response)

        vocabulary, tool_results = await self._resilience.invoke_async(
            _show, operation="show"
        )
        self._vocabulary, self._tool_results = vocabulary, tool_results
        unsound = any(
            not any(character in text for character in _TRIGGER_CHARACTERS)
            for text in vocabulary
        )
        if unsound and not _VOCABULARY_TRIGGER_UNSOUND:
            _VOCABULARY_TRIGGER_UNSOUND = True
            logger.warning(
                "the vocabulary of Ollama model %s holds a control-token text with "
                "neither < nor [; every Ollama adapter in this process now reads "
                "its vocabulary on its first request",
                self.model_name,
            )

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        """Why the server cannot constrain a reply to schema, in the grammar dialect."""
        return schema_refusal(schema, GRAMMAR)

    def _payload_body(
        self,
        messages: List[Message],
        stream: bool,
        options: Dict[str, Any],
        schema: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build the JSON payload from the options _payload_options returned.

        The messages are sent as given, in order, after the role contract is
        checked against the record the /api/show read settled, with every
        control-token text in their content and tool calls made inert once
        the vocabulary is read (_neutral_messages). When the
        served template renders a paired tool turn, an assistant message's
        tool_calls go to the server as [{"function": {"name", "arguments"}}]
        with the arguments as a JSON object, and a tool message is sent as
        role "tool" in position; otherwise both are refused. A schema is sent
        as the top-level format field, as the grammar dialect writes it.
        """
        self._checked_messages(messages)
        self._refuse_images_without_vision(messages)
        if self._vocabulary is not None:
            messages = self._neutral_messages(messages)
        dict_messages: List[Dict[str, Any]] = []
        for msg in messages:
            entry: Dict[str, Any] = {"role": msg.role, "content": msg.content}
            if msg.role == "assistant" and msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "function": {
                            "name": call["function"]["name"],
                            "arguments": plain_data(call["function"]["arguments"]),
                        }
                    }
                    for call in msg.tool_calls
                ]
            # The raw HTTP endpoint takes images as base64 strings; the
            # key is attached only when the message carries images, so a
            # text-only conversation sends the pre-vision payload shape.
            if msg.images:
                entry["images"] = [
                    base64.b64encode(image).decode("ascii") for image in msg.images
                ]
            dict_messages.append(entry)

        body: Dict[str, Any] = {
            "model": self.model_name,
            "messages": dict_messages,
            "stream": stream,
            "options": options,
        }
        if schema is not None:
            body["format"] = prepared_schema(schema, GRAMMAR).schema
        return body

    async def _publish_request(
        self,
        messages: List[Message],
        payload: Dict[str, Any],
        client: Any,
        schema: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Publish the request's ModelRequestEvent, with the server's render when captured.

        Nothing is sent or published with no bus bound. The render is the
        text the server's template produces for this exact payload, asked
        for with a render-only request that runs no inference. While the
        provider's circuit breaker is refusing calls the render is not
        asked for either, since the call it describes will not be sent.
        """
        if not self._observed():
            return
        rendered: Optional[str] = None
        if self.capture_rendered_prompt and not self._resilience.circuit_open():
            rendered = await self._server_render(payload, client)
        # Each name is passed as read; _emit_request refuses one outside the
        # Role vocabulary at run time.
        roles: List[Role] = [
            cast(Role, str(entry["role"])) for entry in payload["messages"]
        ]
        self._emit_request(messages, roles, rendered, response_schema=schema)

    async def _server_render(
        self, payload: Dict[str, Any], client: Any
    ) -> Optional[str]:
        """The prompt text the server renders for payload, or None when it gives none.

        The render is observability: a server that refuses the request, or
        does not answer within the call deadline, is logged and the call
        proceeds. The request asks for at most one token, so a server that
        ignores the render-only flag cannot run a second full generation. A
        server that answers without the rendered text does not support the
        render, so it is logged once and never asked again.
        """
        if not self._server_renders:
            return None
        options = {**payload.get("options", {}), "num_predict": 1}
        body = {
            **payload,
            "options": options,
            "stream": False,
            "_debug_render_only": True,
        }
        try:
            response = await asyncio.wait_for(
                client.post(self.api_url, json=body), self.timeout
            )
            response.raise_for_status()
            data = response.json()
            text = data.get("_debug_info", {}).get("rendered_template")
        except Exception as exc:  # noqa: BLE001 - the render is observability
            logger.warning(
                "the Ollama server did not render the prompt: %s: %s",
                exception_type_name(exc),
                exception_text(exc),
            )
            return None
        if not isinstance(text, str):
            self._server_renders = False
            logger.warning(
                "the Ollama server answered the render request without the "
                "rendered prompt text; it is not asked again"
            )
            return None
        return text

    async def _ainvoke_impl(
        self, messages: List[Message], client: Any, **kwargs: Any
    ) -> Message:
        """Run one chat call on the given client, resilience included."""
        async with self._invocation(messages) as call:
            # A refused option sends nothing; a request that needs /api/show
            # reads it before the payload is built, so the record the payload
            # is checked and neutralized against is settled.
            schema = self._call_response_schema(kwargs)
            options = self._payload_options(kwargs)
            await self._settle_record(messages, client)
            payload = self._payload_body(messages, False, options, schema)
            await self._publish_request(messages, payload, client, schema)

            async def _call() -> Message:
                try:
                    response = await client.post(self.api_url, json=payload)
                    response.raise_for_status()
                    try:
                        response_data = response.json()
                    except ValueError:
                        response_data = None
                    usage = usage_from_ollama_json(response_data)
                    content = _reply_content(response_data, "reply body", usage)
                    return Message(
                        role="assistant", content=content.strip(), usage=usage
                    )
                # Every httpx failure is typed; httpx's own timeout surfaces
                # as the same TIMEOUT as the outer wait_for deadline.
                except httpx.HTTPError as e:
                    raise DegradedResponse.classify(e, provider="ollama") from e

            return call.completed(await self._resilience.invoke_async(_call))

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Make one asynchronous call to the Ollama chat endpoint.

        Raises:
            DegradedResponse: on connection failure, transport timeout, or
                a non-2xx response; the original exception is chained.
                MALFORMED_RESPONSE, carrying the usage the body reports,
                for a body whose content cannot be read.
        """
        self._enforce_model_capability()
        kwargs = self._checked_call_options(kwargs)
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
        kwargs = self._checked_call_options(kwargs)

        async def _bridged() -> Message:
            if not isinstance(self.client, httpx.AsyncClient):
                return await self._ainvoke_impl(messages, self.client, **kwargs)
            client = httpx.AsyncClient(timeout=self.timeout, limits=_uncapped_limits())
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
        schema = self._call_response_schema(kwargs)
        options = self._payload_options(kwargs)
        await self._settle_record(messages, client)
        payload = self._payload_body(messages, True, options, schema)
        await self._publish_request(messages, payload, client, schema)

        async def _call() -> AsyncIterator[Message]:
            try:
                async with client.stream(
                    "POST", self.api_url, json=payload
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if line:
                            chunk: Any
                            try:
                                chunk = json.loads(line)
                            except ValueError:
                                chunk = None
                            # The terminal frame (done true) carries the
                            # usage fields; it is yielded as the final
                            # chunk so the record reaches the consumer.
                            usage = (
                                usage_from_ollama_json(chunk)
                                if type(chunk) is dict and chunk.get("done") is True
                                else None
                            )
                            delta = _reply_content(chunk, "stream line", usage)
                            if delta or usage is not None:
                                yield Message(
                                    role="assistant", content=delta, usage=usage
                                )
            # As in ainvoke, every httpx failure is typed, and a transport
            # timeout classifies to the same TIMEOUT as the per-chunk deadline.
            except httpx.HTTPError as e:
                raise DegradedResponse.classify(e, provider="ollama") from e

        async for msg in self._resilience.stream_async(_call):
            yield msg

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        """
        Stream chunks of the model's response asynchronously.

        The final chunk carries the provider's usage record (Ollama sends
        the counts and done_reason on its terminal frame); earlier chunks
        carry none.

        Raises:
            DegradedResponse: on connection failure, transport timeout, or
                a non-2xx response, rather than yielding an error chunk.
                MALFORMED_RESPONSE for a line whose content cannot be read,
                carrying the usage of a terminal frame.
        """
        self._enforce_model_capability()
        kwargs = self._checked_call_options(kwargs)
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
        threads. As in astream, the final chunk carries the usage record.
        """
        self._enforce_model_capability()
        kwargs = self._checked_call_options(kwargs)
        ephemeral = isinstance(self.client, httpx.AsyncClient)
        client = (
            httpx.AsyncClient(timeout=self.timeout, limits=_uncapped_limits())
            if ephemeral
            else self.client
        )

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

    def get_model_capabilities(self) -> ModelCapabilities:
        """Describe the model's capabilities.

        tool_results is False until the first request that needs the
        server's /api/show reply reads it (see _settle_record), and the value
        read from it after that; the record makes no request of its own.
        guaranteed_concurrent_calls is None: the adapter builds its httpx
        clients with no connection cap.
        """
        # The adapter sends no OpenAI-style tool definitions, and the
        # served model's context length is not read from the server.
        return ModelCapabilities(
            streaming=True,
            tool_calling=False,
            vision=self.vision,
            max_context_window=None,
            # Every neutral option, and response_schema, which the server
            # takes as its format field.
            generation_options=GENERATION_OPTION_NAMES | {"response_schema"},
            tool_results=self._tool_results is True,
            # Ollama's options.stop states no limit.
            max_stop_sequences=None,
            # The adapter builds its httpx clients with no connection cap.
            guaranteed_concurrent_calls=None,
        )
