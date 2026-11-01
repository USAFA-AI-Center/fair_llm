# <NOT_REVIEWED>
"""The model adapter for local models served by Ollama.

It reads what the served model declares from the server, turns a ModelRequest into
the JSON body of one chat call, and makes that call. ChatModel, which drives it, does
the rest. It requires a running Ollama instance (for example, ollama run llama3).
"""

import asyncio
import base64
import json
from contextlib import aclosing
from functools import partial
from types import MappingProxyType
from typing import (
    Any,
    AsyncGenerator,
    AsyncIterator,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    cast,
)
from urllib.parse import urlsplit, urlunsplit

import httpx

from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.model_adapter import AbstractModelAdapter
from fairlib.core.json_utils import plain_data
from fairlib.core.limits import (
    exact_isinstance,
    exception_text,
    exception_type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.message import MediaBlock, Message, ToolCallBlock, Usage
from fairlib.core.model_events import (
    ModelEvent,
    ModelFinished,
    ModelRequest,
    PreparedRequest,
    RenderedPrompt,
    TextDelta,
)
from fairlib.core.types import ModelCapabilities, ModelDescription
from fairlib.modules.mal.client_per_loop import ClientPerLoop, new_http_client
from fairlib.modules.mal.resilience import Resilience, log_breaker_change
from fairlib.modules.mal.schema_dialects import (
    GRAMMAR,
    prepared_schema,
    schema_refusal,
)
from fairlib.modules.mal.usage_mapping import finished_usage, usage_from_ollama_json

logger = get_logger(__name__)

# The image types the server's chat endpoint decodes.
_IMAGE_MEDIA_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})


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


def _ollama_options(options: Mapping[str, Any]) -> Dict[str, Any]:
    """The request's options under Ollama's names, as the JSON the endpoint reads.

    max_tokens is the provider-neutral output budget; Ollama calls it num_predict.
    The endpoint takes a list of stop sequences, so a single stop string is its one
    entry.

    Raises:
        ConfigurationError: When a value cannot be written as JSON.
    """
    mapped = plain_data(options)
    if "max_tokens" in mapped:
        mapped["num_predict"] = mapped.pop("max_tokens")
    stop = mapped.get("stop")
    if type(stop) is str:
        mapped["stop"] = [stop]
    try:
        json.dumps(mapped)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            "generation options must be JSON-serializable for the Ollama "
            f"endpoint: {exception_text(exc)}"
        ) from exc
    return mapped


def _turn(message: Message) -> Dict[str, Any]:
    """One message on the wire: its role, its text, and its tool calls and images if any.

    The endpoint takes images as base64 strings. The keys are attached only when the
    message carries them, and tool calls only on an assistant message.
    """
    entry: Dict[str, Any] = {"role": message.role, "content": message.text}
    calls: List[Dict[str, Any]] = []
    images: List[str] = []
    for block in message.content:
        if exact_isinstance(block, ToolCallBlock):
            calls.append(
                {
                    "function": {
                        "name": block.name,
                        "arguments": plain_data(block.arguments),
                    }
                }
            )
        elif exact_isinstance(block, MediaBlock):
            images.append(base64.b64encode(block.data).decode("ascii"))
    if calls and message.role == "assistant":
        entry["tool_calls"] = calls
    if images:
        entry["images"] = images
    return entry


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


# The token types of a GGUF vocabulary: a control token, and a token the
# model's author added.
_CONTROL_TOKEN_TYPE = 3
_ADDED_TOKEN_TYPE = 4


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


class OllamaAdapter(AbstractModelAdapter):
    """The model adapter for an Ollama server's /api/chat endpoint.

    Pass it to ChatModel: ChatModel(OllamaAdapter("llama3"), options={"num_predict":
    512}). A call's response_schema is sent as the request's top-level format field,
    in the grammar schema dialect (fairlib.modules.mal.schema_dialects), and the
    server constrains the reply to it; every other option is sent under options.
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
            ConfigurationError: If timeout is zero, negative, NaN, or
                non-numeric, if host is not a credential-free http(s) URL, or
                if the adapter cannot build its HTTP client (the shared TLS
                context failing to build from a bad SSL_CERT_FILE, say), the
                cause chained.
        """
        # Cleared when the server answers a render request without the text.
        self._server_renders = True
        # None until settle reads the server's verbose /api/show reply; then
        # whether the served template renders a paired tool turn, and the
        # model's control-token texts.
        self._tool_results: Optional[bool] = None
        self._vocabulary: Optional[frozenset[str]] = None
        self.model_name = model_name
        self.vision = bool(vision)
        self.host = _parse_ollama_host(host)
        parsed = urlsplit(self.host)
        # The transport's port: the URL's, else 443 for https and 80 for http, as
        # httpx goes. The parse above refused a URL with no hostname.
        self._egress = (
            (
                cast(str, parsed.hostname),
                parsed.port or (443 if parsed.scheme == "https" else 80),
            ),
        )
        self.api_url = f"{self.host}/api/chat"
        self.show_url = f"{self.host}/api/show"
        self._resilience = Resilience(
            provider="ollama", timeout=timeout, emit=log_breaker_change
        )
        self.timeout = self._resilience.timeout
        self._clients = ClientPerLoop(partial(new_http_client, timeout=self.timeout))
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
            adapter_kwargs={"host": self.host, "vision": self.vision},
        )

    def network_egress(self) -> Sequence[Tuple[str, int]]:
        """The server the host URL names, on the port the transport contacts."""
        return self._egress

    def estimate_token_count(self, text: str) -> int:
        return len(text) // 4

    async def settle(self) -> None:
        """Read the server's verbose /api/show reply for this model, once.

        The reply settles whether the served model renders a paired tool turn (see
        _declares_tool_results) and its control-token vocabulary (see
        _show_vocabulary); both are kept for the adapter's life. The read runs under
        the adapter's deadline and circuit breaker, so an open breaker sends nothing,
        and the reply is parsed off the event loop. A failed read is not kept, so the
        next call reads again; two first calls at once may both read, which costs
        only time.

        Raises:
            DegradedResponse: When the transport fails (the server cannot be reached,
                times out, or breaks the exchange), the server answers with a non-2xx
                status, or it answers with a body that is not a JSON object or carries
                no tokenizer arrays (MALFORMED_RESPONSE).
        """
        if self._vocabulary is not None:
            return

        async def show() -> Tuple[frozenset[str], bool]:
            client = self._clients.current()
            try:
                response = await client.post(
                    self.show_url, json={"model": self.model_name, "verbose": True}
                )
                response.raise_for_status()
            except httpx.HTTPError as e:
                raise DegradedResponse.classify(e, provider="ollama") from e
            return await asyncio.to_thread(_settled_show, response)

        vocabulary, tool_results = await self._resilience.invoke_async(
            show, operation="show"
        )
        # The vocabulary goes last: it is what says the read was made.
        self._tool_results = tool_results
        self._vocabulary = vocabulary

    def control_token_texts(self) -> frozenset[str]:
        """The served model's control-token texts, as its verbose /api/show reply names them.

        See _show_vocabulary for the rule.

        Raises:
            ConfigurationError: Until settle has read them; they are never guessed.
        """
        if self._vocabulary is None:
            raise ConfigurationError(
                "OllamaAdapter has not read its control-token vocabulary yet: settle "
                "reads it from the server's /api/show, and ChatModel awaits settle on "
                "every call."
            )
        return self._vocabulary

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        """Why the server cannot constrain a reply to schema, in the grammar dialect."""
        return schema_refusal(schema, GRAMMAR)

    def prepare(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
        """The chat request's JSON body, and whether generate asks for its render.

        request holds the body. A message's tool calls go to the server as
        [{"function": {"name", "arguments"}}] with the arguments as a JSON object, and
        a tool message is sent as role "tool" in position. A schema is sent as the
        top-level format field, as the grammar dialect writes it. render is whether
        capture wants the text the server's template renders.

        Raises:
            ConfigurationError: When an option cannot be written as JSON; the body goes
                to the endpoint as JSON, so this is a wiring error the caller fixes.
        """
        body: Dict[str, Any] = {
            "model": self.model_name,
            "messages": [_turn(message) for message in request.messages],
            "stream": stream,
            "options": _ollama_options(request.options),
        }
        if request.response_schema is not None:
            body["format"] = prepared_schema(request.response_schema, GRAMMAR).schema
        return PreparedRequest(
            {"request": body, "render": request.capture},
            tuple(message.role for message in request.messages),
        )

    async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
        """Make the one chat call the payload states, its render first under capture.

        Raises:
            DegradedResponse: On a connection failure, a transport timeout, or a
                non-2xx response, the original exception chained. MALFORMED_RESPONSE,
                carrying the usage the body reports, for a body or stream line whose
                content cannot be read.
        """
        prepared = cast(Dict[str, Any], payload)
        body: Dict[str, Any] = prepared["request"]
        if prepared["render"] and not self._resilience.circuit_open():
            rendered = await self._server_render(body)
            if rendered is not None:
                yield RenderedPrompt(rendered)
        if body["stream"]:
            async with aclosing(
                self._resilience.stream_async(lambda: self._stream(body))
            ) as events:
                async for event in events:
                    yield event
            return
        reply = await self._resilience.invoke_async(lambda: self._reply(body))
        if reply.text:
            yield TextDelta(reply.text)
        yield ModelFinished(reply)

    async def _server_render(self, body: Dict[str, Any]) -> Optional[str]:
        """The prompt text the server renders for body, or None when it gives none.

        The render is observability: a server that refuses the request, or
        does not answer within the call deadline, is logged and the call
        proceeds, and capture then publishes the payload. The request runs no
        inference and asks for at most one token, so a server that ignores the
        render-only flag cannot run a second full generation. A server that
        answers without the rendered text does not support the render, so it
        is logged once and never asked again.
        """
        if not self._server_renders:
            return None
        asked = {
            **body,
            "options": {**body["options"], "num_predict": 1},
            "stream": False,
            "_debug_render_only": True,
        }
        try:
            client = self._clients.current()
            response = await asyncio.wait_for(
                client.post(self.api_url, json=asked), self.timeout
            )
            response.raise_for_status()
            text = response.json().get("_debug_info", {}).get("rendered_template")
        except Exception as exc:  # noqa: BLE001 - the render is observability
            logger.warning(
                "the Ollama server did not render the prompt: %s: %s",
                exception_type_name(exc),
                exception_text(exc),
            )
            return None
        if type(text) is not str:
            self._server_renders = False
            logger.warning(
                "the Ollama server answered the render request without the "
                "rendered prompt text; it is not asked again"
            )
            return None
        return text

    async def _reply(self, body: Dict[str, Any]) -> Message:
        """One whole reply."""
        client = self._clients.current()
        try:
            response = await client.post(self.api_url, json=body)
            response.raise_for_status()
            try:
                data = response.json()
            except ValueError:
                data = None
        # Every httpx failure is typed; httpx's own timeout surfaces as the
        # same TIMEOUT as the outer deadline.
        except httpx.HTTPError as e:
            raise DegradedResponse.classify(e, provider="ollama") from e
        usage = usage_from_ollama_json(data)
        content = _reply_content(data, "reply body", usage)
        return Message.assistant(content.strip(), usage=finished_usage(usage))

    async def _stream(self, body: Dict[str, Any]) -> AsyncGenerator[ModelEvent, None]:
        """The events of one stream; the server reports usage only on its terminal frame."""
        client = self._clients.current()
        usage: Optional[Usage] = None
        try:
            async with client.stream("POST", self.api_url, json=body) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    chunk: Any
                    try:
                        chunk = json.loads(line)
                    except ValueError:
                        chunk = None
                    if type(chunk) is dict and chunk.get("done") is True:
                        usage = usage_from_ollama_json(chunk)
                    text = _reply_content(chunk, "stream line", usage)
                    if text:
                        yield TextDelta(text)
        except httpx.HTTPError as e:
            raise DegradedResponse.classify(e, provider="ollama") from e
        yield ModelFinished(Message.assistant(""), finished_usage(usage))

    def get_model_capabilities(self) -> ModelCapabilities:
        """Describe the model's capabilities.

        tool_results is None until settle reads the server's /api/show, and the
        value read from it after that. guaranteed_concurrent_calls is None: the
        adapter builds its httpx clients with no connection cap.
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
            tool_results=self._tool_results,
            # Ollama's options.stop states no limit.
            max_stop_sequences=None,
            # The adapter builds its httpx clients with no connection cap.
            guaranteed_concurrent_calls=None,
            input_media=_IMAGE_MEDIA_TYPES if self.vision else frozenset(),
        )
