# <NOT_REVIEWED>
"""The model adapter for Google's Gemini models.

Reaches the public Gemini API through the google-genai SDK. The leading run of
system messages becomes the request's system_instruction, assistant turns take the
model role the API uses, and images ride as inline data parts typed by their own
bytes. ChatModel, which drives it, does the rest.
"""

import os
from contextlib import aclosing
from functools import partial
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    AsyncIterator,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

if TYPE_CHECKING:
    from google import genai
    from google.genai import errors as genai_errors
    from google.genai import types as genai_types

    GENAI_INSTALLED = True
else:
    try:
        from google import genai
        from google.genai import errors as genai_errors
        from google.genai import types as genai_types

        GENAI_INSTALLED = True
    except ImportError:
        GENAI_INSTALLED = False

from fairlib.core.errors import AdapterError, ConfigurationError, DegradedResponse
from fairlib.core.generation_options import (
    CALL_ONLY_OPTION_NAMES,
    GENERATION_OPTION_NAMES,
)
from fairlib.core.interfaces.model_adapter import AbstractModelAdapter
from fairlib.core.limits import (
    bounded,
    exact_bytes,
    exact_isinstance,
    exception_text,
    optional_int,
)
from fairlib.core.log import get_logger
from fairlib.core.message import Message, Role, Usage
from fairlib.core.model_events import (
    ModelEvent,
    ModelFinished,
    ModelRequest,
    PreparedRequest,
    TextDelta,
    UsageDelta,
)
from fairlib.core.types import ModelCapabilities, ModelDescription
from fairlib.modules.mal.client_per_loop import ClientPerLoop
from fairlib.modules.mal.resilience import Resilience, log_breaker_change, retyped
from fairlib.modules.mal.schema_dialects import (
    GEMINI,
    RAW_OUTPUT_CHARS,
    prepared_schema,
    schema_refusal,
)
from fairlib.modules.mal.usage_mapping import (
    finished_usage,
    stream_partial_usage,
    usage_from_gemini_response,
)

logger = get_logger(__name__)

# The public Gemini API host the adapter declares as its network egress.
DEFAULT_GEMINI_HOST: Tuple[str, int] = ("generativelanguage.googleapis.com", 443)

# Environment variables consulted, in order, when no api_key is passed.
GEMINI_API_KEY_ENVS: Tuple[str, ...] = ("GEMINI_API_KEY", "GOOGLE_API_KEY")

# Image formats the API accepts, identified by the bytes themselves so a
# caller never has to name a MIME type beside the image.
_IMAGE_SIGNATURES: Tuple[Tuple[bytes, str], ...] = (
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)
_HEIC_BRANDS = frozenset({b"heic", b"heix", b"hevc", b"hevx"})
_HEIF_BRANDS = frozenset({b"mif1", b"msf1", b"heif"})
_IMAGE_MEDIA_TYPES = frozenset(
    {"image/gif", "image/heic", "image/heif", "image/jpeg", "image/png", "image/webp"}
)

# The generation option names the chat contract shares with the other
# adapters, mapped onto the SDK's names.
_OPTION_ALIASES: Dict[str, str] = {
    "max_tokens": "max_output_tokens",
    "stop": "stop_sequences",
}

# What the API says on a plain 400 of a key it does not know and of a prompt over
# the window, where the status alone would read as a bad request.
_WORDED_KINDS: Tuple[Tuple[str, DegradedResponse.Kind], ...] = (
    ("api key not valid", DegradedResponse.Kind.AUTH),
    ("exceeds the maximum number of tokens", DegradedResponse.Kind.CONTEXT_LENGTH),
)

# The request options a call may set: sampling, budget, stop, seed, output
# shape, thinking, and safety. response_schema is fairlib's neutral JSON
# Schema option, sent as response_json_schema; the SDK's own OpenAPI-subset
# response_schema field is not a call option. Every other field of the SDK's request config
# is refused, because some of them (http_options, and whatever a later SDK
# adds) change where or how the request travels rather than what the model
# generates, and the destination is fixed by this class, not by a call.
GENERATION_OPTIONS: frozenset[str] = frozenset(
    {
        "candidate_count",
        "frequency_penalty",
        "max_output_tokens",
        "presence_penalty",
        "response_json_schema",
        "response_mime_type",
        "response_schema",
        "safety_settings",
        "seed",
        "stop_sequences",
        "temperature",
        "thinking_config",
        "top_k",
        "top_p",
    }
)

# The real types an image entry may have; exact_isinstance verifies one of
# them before the buffer is read.
_ImageBytes = Union[bytes, bytearray, memoryview]


def image_mime_type(data: object) -> Optional[str]:
    """Return the MIME type the image bytes declare, or None when unknown.

    The bytes are read through the base type, so a subclass with its own
    reading hooks cannot misreport the format; a value that is not bytes at
    all is unknown.
    """
    if not exact_isinstance(data, (bytes, bytearray, memoryview)):
        return None
    data = exact_bytes(cast(_ImageBytes, data))
    for signature, mime in _IMAGE_SIGNATURES:
        if data.startswith(signature):
            return mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[4:8] == b"ftyp":
        brand = data[8:12]
        if brand in _HEIC_BRANDS:
            return "image/heic"
        if brand in _HEIF_BRANDS:
            return "image/heif"
    return None


def _status_code_of(exc: BaseException) -> Optional[int]:
    """The HTTP status a google-genai APIError carries on its code attribute.

    Any other exception carries none. The class is read by its real type, so
    an object that only claims to be an APIError is not asked for a code.
    """
    if not GENAI_INSTALLED:
        return None
    if exact_isinstance(exc, genai_errors.APIError):
        return optional_int(exc.code)
    return None


def _text_of(response: object) -> Optional[str]:
    """The concatenated text of the first candidate, or None when there is none."""
    try:
        text = response.text  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - the response is provider data
        return None
    return text if exact_isinstance(text, str) else None


class GeminiAdapter(AbstractModelAdapter):
    """Adapter for Google Gemini models via the google-genai SDK.

    Pass it to ChatModel: ChatModel(GeminiAdapter()). The SDK's own request timeout
    bounds a hung call and the shared Resilience deadline and breaker sit on top of
    it. A call's response_schema (or its synonym response_json_schema) is sent as
    response_json_schema in the gemini dialect
    (fairlib.modules.mal.schema_dialects), with response_mime_type
    application/json.
    """

    # The request config fields a call may set beyond the neutral options:
    # output shape, thinking, safety, candidate count and the API's own
    # budget, stop and JSON Schema names.
    provider_option_names = GENERATION_OPTIONS - (
        GENERATION_OPTION_NAMES | CALL_ONLY_OPTION_NAMES
    )
    # The API's own budget, stop and JSON Schema names spell the neutral
    # max_tokens, stop and response_schema, so they get those options'
    # checks and never ride beside them.
    provider_option_aliases = MappingProxyType(
        {
            "max_output_tokens": "max_tokens",
            "response_json_schema": "response_schema",
            "stop_sequences": "stop",
        }
    )

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-3.6-flash",
        timeout: Optional[float] = None,
    ):
        """
        Args:
            api_key: Gemini API key; read from GEMINI_API_KEY, then
                GOOGLE_API_KEY, when omitted.
            model_name: Gemini model to call.
            timeout: Wall-clock deadline in seconds per call; None means
                no deadline.

        Raises:
            MissingExtraError: If google-genai is not installed (the gemini
                extra).
            AdapterError: If no API key is available.
            ConfigurationError: If timeout is zero, negative, NaN, or
                non-numeric.
        """
        if not GENAI_INSTALLED:
            from fairlib.core.optional_deps import missing_extra_error

            missing_extra_error(
                extra="gemini", purpose="GeminiAdapter", package="google-genai"
            )

        resolved_api_key = api_key
        for env_name in GEMINI_API_KEY_ENVS:
            if resolved_api_key:
                break
            resolved_api_key = os.getenv(env_name)
        if not resolved_api_key:
            raise AdapterError(
                "Gemini API key not found. Please provide it directly or set "
                "the GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable.",
                provider="gemini",
            )

        self._resilience = Resilience(
            provider="gemini", timeout=timeout, emit=log_breaker_change
        )
        self.timeout = self._resilience.timeout
        self.model_name = model_name
        http_options: Dict[str, Any] = {}
        if self.timeout is not None:
            # The SDK measures its request timeout in milliseconds.
            http_options["timeout"] = int(self.timeout * 1000)
        self._clients = ClientPerLoop(
            partial(
                genai.Client,
                api_key=resolved_api_key,
                http_options=genai_types.HttpOptions(**http_options),
            )
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter=type(self).__name__,
            model_name=self.model_name,
            provider="gemini",
            adapter_kwargs={},
        )

    def network_egress(self) -> Sequence[Tuple[str, int]]:
        return (DEFAULT_GEMINI_HOST,)

    def estimate_token_count(self, text: str) -> int:
        return len(text) // 4

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        """Why the API cannot constrain a reply to schema (the gemini dialect)."""
        return schema_refusal(schema, GEMINI)

    def _image_part(self, image: bytes) -> Dict[str, Any]:
        """The inline image part, refusing bytes of an unknown format.

        Raises:
            ConfigurationError: When the bytes are not a format the API
                accepts; the image is refused on the typed channel rather
                than sent under a guessed type or dropped.
        """
        mime = image_mime_type(image)
        if mime is None:
            raise ConfigurationError(
                f"{type(self).__name__} received an image whose format could "
                "not be identified from its bytes; send JPEG, PNG, WebP, GIF, "
                "or HEIC/HEIF image data."
            )
        return {"inline_data": {"mime_type": mime, "data": exact_bytes(image)}}

    def _contents(
        self, messages: Sequence[Message]
    ) -> Tuple[Optional[str], List[Dict[str, Any]]]:
        """Split messages into the system instruction and the contents list.

        The leading run of system messages is the top-level system
        instruction, joined in order; the API takes it as text only, so a
        system message carrying images is refused rather than sent without
        them. Every other message is sent in order, assistant turns in the
        model role.

        Raises:
            ConfigurationError: When a system message carries images, or an
                image's format cannot be identified.
        """
        system_parts: List[str] = []
        contents: List[Dict[str, Any]] = []
        for message in messages:
            if message.role == "system":
                if message.images:
                    raise ConfigurationError(
                        f"{type(self).__name__} cannot carry images on a system "
                        "message: the API's system instruction is text only. "
                        "Send the images on a user message."
                    )
                system_parts.append(message.text)
                continue
            parts: List[Dict[str, Any]] = []
            if message.text or not message.images:
                parts.append({"text": message.text})
            parts.extend(self._image_part(image) for image in message.images)
            contents.append(
                {
                    "role": "model" if message.role == "assistant" else "user",
                    "parts": parts,
                }
            )
        system_instruction = "\n\n".join(system_parts) if system_parts else None
        return system_instruction, contents

    def _config(self, request: ModelRequest, system: Optional[str]) -> Dict[str, Any]:
        """The request config: the options under the SDK's names, as plain data.

        The SDK's config type reads it here, so a value the API rejects is refused
        before the call and not reported as a provider failure.

        Raises:
            ConfigurationError: When a call names a response_schema beside a
                response_mime_type other than application/json, or the SDK's
                config type refuses a value.
        """
        config = {
            _OPTION_ALIASES.get(name, name): value
            for name, value in request.options.items()
        }
        if request.response_schema is not None:
            mime = config.get("response_mime_type", "application/json")
            if mime != "application/json":
                raise ConfigurationError(
                    f"{type(self).__name__} sends a response_schema as JSON; a "
                    "call naming one sets no response_mime_type but "
                    "application/json."
                )
            config["response_json_schema"] = prepared_schema(
                request.response_schema, GEMINI
            ).schema
            config["response_mime_type"] = "application/json"
        if system is not None:
            config["system_instruction"] = system
        try:
            genai_types.GenerateContentConfig(**config)
        except Exception as exc:  # noqa: BLE001 - the SDK validates the options
            raise ConfigurationError(
                f"{type(self).__name__} cannot send a generation option: "
                f"{exception_text(exc)}"
            ) from exc
        return config

    def prepare(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
        """The arguments of one generate_content call, and whether generate streams it.

        Raises:
            ConfigurationError: When a system message carries images, an image's
                format cannot be identified, or the options cannot be sent.
        """
        system, contents = self._contents(request.messages)
        arguments = {
            "model": self.model_name,
            "contents": contents,
            "config": self._config(request, system),
        }
        roles: List[Role] = ["system"] if system is not None else []
        roles.extend(
            "assistant" if entry["role"] == "model" else "user" for entry in contents
        )
        return PreparedRequest({"request": arguments, "stream": stream}, tuple(roles))

    def _reply(self, response: Any) -> Message:
        """Turn the SDK response into the assistant Message.

        A candidate that stopped before producing any text (a thinking
        model that spent a small output budget on its thoughts, or a
        safety stop) is a reply with empty content whose usage carries the
        stop reason; the caller branches on done_reason, which is the
        point of the usage contract.

        Raises:
            DegradedResponse: When the response carries no candidate with
                a stop reason at all (a blocked prompt, or a body the SDK
                could not shape), carrying the usage the response reports
                (a blocked prompt is counted), so the call is charged.
        """
        text = _text_of(response)
        usage = usage_from_gemini_response(response)
        if text is None:
            if usage is None or usage.done_reason is None:
                raise DegradedResponse.for_kind(
                    DegradedResponse.Kind.MALFORMED_RESPONSE,
                    "Gemini returned a response with no candidate.",
                    provider="gemini",
                    raw_output=bounded(repr(response), RAW_OUTPUT_CHARS),
                    usage=usage,
                )
            text = ""
        return Message.assistant(text, usage=finished_usage(usage))

    def _degraded(self, exc: Exception) -> DegradedResponse:
        """The typed failure of a raw one; the API words some on a plain 400."""
        failure = DegradedResponse.classify(
            exc, provider="gemini", status_code=_status_code_of(exc)
        )
        text = (failure.raw_output or "").lower()
        for words, kind in _WORDED_KINDS:
            if words in text:
                return retyped(failure, kind)
        return failure

    async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
        """Make the one call the payload states.

        A call that does not stream yields no UsageDelta: its one response holds
        the usage, on its finish or on its failure.

        Raises:
            DegradedResponse: When the Gemini client raises, the original exception
                chained; MALFORMED_RESPONSE, carrying the usage the response
                reports, when it carries no candidate.
        """
        prepared = cast(Dict[str, Any], payload)
        arguments: Dict[str, Any] = prepared["request"]
        if prepared["stream"]:
            async with aclosing(
                self._resilience.stream_async(lambda: self._stream(arguments))
            ) as events:
                async for event in events:
                    yield event
            return
        reply = await self._resilience.invoke_async(lambda: self._whole(arguments))
        if reply.text:
            yield TextDelta(reply.text)
        yield ModelFinished(reply)

    async def _whole(self, arguments: Dict[str, Any]) -> Message:
        client = self._clients.current()
        try:
            response = await client.aio.models.generate_content(**arguments)
        except Exception as e:
            raise self._degraded(e) from e
        return self._reply(response)

    async def _stream(
        self, arguments: Dict[str, Any]
    ) -> AsyncGenerator[ModelEvent, None]:
        """The events of one stream.

        The counts on a chunk are cumulative and the terminal chunk carries the
        finish reason, so the last usage read is the finish's. A mid-stream chunk
        whose counts changed gives a UsageDelta (stream_partial_usage), so a stream
        that fails before its end is charged what the provider counted.
        """
        usage: Optional[Usage] = None
        counted_so_far: Optional[Usage] = None
        client = self._clients.current()
        try:
            stream = await client.aio.models.generate_content_stream(**arguments)
            async for chunk in stream:
                text = _text_of(chunk)
                reported = usage_from_gemini_response(chunk)
                usage = reported if reported is not None else usage
                if text:
                    yield TextDelta(text)
                counted = stream_partial_usage(reported, counted_so_far)
                if counted is not None:
                    counted_so_far = counted
                    yield UsageDelta(counted)
        except Exception as e:
            raise self._degraded(e) from e
        yield ModelFinished(Message.assistant(""), finished_usage(usage))

    def control_token_texts(self) -> frozenset[str]:
        """An empty set: the wire carries each role as structure, never as text.

        Gemini's API sends each role as a structured field, so no message text
        can spell a turn marker.
        """
        return frozenset()

    def get_model_capabilities(self) -> ModelCapabilities:
        """Describe the model's known capabilities.

        Gemini models are natively multimodal, so vision is declared and the
        payload path carries each image format the API accepts.
        guaranteed_concurrent_calls is 100, what google-genai's asynchronous client
        carries at once on httpx's default pool; with aiohttp installed it runs there
        with no connection limit.
        """
        return ModelCapabilities(
            streaming=True,
            tool_calling=False,
            vision=True,
            input_media=_IMAGE_MEDIA_TYPES,
            max_context_window=1048576,
            # The API answers 400 "Penalty is not enabled for this model"
            # for the two penalties, so they are refused before the call
            # rather than reported as a provider failure.
            generation_options=frozenset(
                {
                    "max_tokens",
                    "response_schema",
                    "seed",
                    "stop",
                    "temperature",
                    "top_k",
                    "top_p",
                }
            ),
            tool_results=False,
            # The Gemini API refuses more than 5 stop sequences.
            max_stop_sequences=5,
            # The size of httpx's default pool, the client's transport without aiohttp.
            guaranteed_concurrent_calls=100,
        )
