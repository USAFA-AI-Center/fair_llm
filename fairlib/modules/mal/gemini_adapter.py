# <NOT_REVIEWED>
"""Google Gemini adapter implementing AbstractChatModel.

Reaches the public Gemini API through the google-genai SDK. The leading run
of system messages becomes the request's system_instruction (a system
message after the conversation begins is refused by the role contract),
assistant turns take the model role the API uses, and images ride as inline
data parts typed by their own bytes.
"""

import os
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
    canonical_option_names,
)
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.limits import (
    bounded,
    exact_bytes,
    exact_isinstance,
    exception_text,
    optional_int,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.message import Message, Role, Usage
from fairlib.core.types import ModelCapabilities, ModelDescription
from fairlib.modules.mal.resilience import Resilience
from fairlib.modules.mal.schema_dialects import (
    GEMINI,
    RAW_OUTPUT_CHARS,
    prepared_schema,
    schema_refusal,
)
from fairlib.modules.mal.usage_mapping import (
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

# The generation option names the chat contract shares with the other
# adapters, mapped onto the SDK's names.
_OPTION_ALIASES: Dict[str, str] = {
    "max_tokens": "max_output_tokens",
    "stop": "stop_sequences",
}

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


def _payload_roles(request: Dict[str, Any]) -> List[Role]:
    """The roles the API receives, in fairlib's vocabulary.

    The system instruction travels in the config, outside the contents,
    and counts as one leading system turn; the API's model role is
    fairlib's assistant.
    """
    config = request.get("config")
    has_system = getattr(config, "system_instruction", None) is not None
    roles: List[Role] = ["system"] if has_system else []
    for content in request.get("contents", ()):
        role = getattr(content, "role", None)
        # Any other name is passed as read; _emit_request refuses one
        # outside the Role vocabulary at run time.
        roles.append("assistant" if role == "model" else cast(Role, str(role)))
    return roles


class GeminiAdapter(AbstractChatModel):
    """Adapter for Google Gemini models via the google-genai SDK.

    One client serves the synchronous and asynchronous paths; the SDK's
    own request timeout bounds a hung call and the shared Resilience
    deadline and breaker sit on top of it for the async paths. A call's
    response_schema (or its synonym response_json_schema) is sent as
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
        options: Optional[Dict[str, Any]] = None,
    ):
        """
        Args:
            api_key: Gemini API key; read from GEMINI_API_KEY, then
                GOOGLE_API_KEY, when omitted.
            model_name: Gemini model to call.
            timeout: Wall-clock deadline in seconds per call; None means
                no deadline.
            options: Generation options sent with every call (for example
                max_tokens or temperature), the same names a call may pass;
                a call's own options override them key by key. Expressible
                in settings.yml like every other adapter kwarg, and checked
                here so a name outside GENERATION_OPTIONS fails at wiring
                time.

        Raises:
            MissingExtraError: If google-genai is not installed (the gemini
                extra).
            AdapterError: If no API key is available.
            ConfigurationError: If timeout is zero, negative, NaN, or
                non-numeric, or an option is not a generation option.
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
            provider="gemini", timeout=timeout, emit=self._emit_event
        )
        self.timeout = self._resilience.timeout
        self.model_name = model_name
        self.options: Dict[str, Any] = self._generation_names(
            self._checked_persisted_options(options or {})
        )
        http_options: Dict[str, Any] = {}
        if self.timeout is not None:
            # The SDK measures its request timeout in milliseconds.
            http_options["timeout"] = int(self.timeout * 1000)
        self.client = genai.Client(
            api_key=resolved_api_key,
            http_options=genai_types.HttpOptions(**http_options),
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter=type(self).__name__,
            model_name=self.model_name,
            provider="gemini",
            adapter_kwargs={"options": dict(self.options)},
        )

    def _generation_names(self, options: Dict[str, Any]) -> Dict[str, Any]:
        """Alias the shared option names onto the SDK's.

        The names were already held to the option rule
        (AbstractChatModel._checked_option_names), which refuses every name
        this adapter does not carry and a mapping that names a neutral
        option beside its SDK synonym, so each SDK field has one source.
        """
        aliased: Dict[str, Any] = {}
        # Names are read through the base str, so a subclass cannot pass the
        # check under one name and reach the SDK under another.
        names = canonical_option_names(options, f"{type(self).__name__} options")
        for name, value in names.items():
            field = _OPTION_ALIASES.get(name, name)
            if field == "stop_sequences" and type(value) is str:
                # The SDK takes a list; a single stop string is its one entry.
                value = [value]
            aliased[field] = value
        return aliased

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        """Why the API cannot constrain a reply to schema (the gemini dialect)."""
        return schema_refusal(schema, GEMINI)

    def _image_part(self, image: object) -> Any:
        """Build the inline image part, refusing bytes of an unknown format.

        The image is read through the base bytes type first, so a subclass
        with its own reading hooks can neither raise out of the adapter nor
        report one format while carrying another; the sniff and the request
        both see the same materialized bytes.

        Raises:
            ConfigurationError: When the image is not bytes at all, or its
                bytes are not a format the API accepts; the image is
                refused on the typed channel rather than sent under a
                guessed type or dropped.
        """
        if not exact_isinstance(image, (bytes, bytearray, memoryview)):
            raise ConfigurationError(
                f"{type(self).__name__} received an image that is not bytes "
                f"({type_name(image)}); Message.images carries raw image bytes."
            )
        data = exact_bytes(cast(_ImageBytes, image))
        mime = image_mime_type(data)
        if mime is None:
            raise ConfigurationError(
                f"{type(self).__name__} received an image whose format could "
                "not be identified from its bytes; send JPEG, PNG, WebP, GIF, "
                "or HEIC/HEIF image data."
            )
        return genai_types.Part.from_bytes(data=data, mime_type=mime)

    def _prepare_messages(
        self, messages: List[Message]
    ) -> Tuple[Optional[str], List[Any]]:
        """Split messages into the system instruction and the contents list.

        The leading run of system messages is the top-level system
        instruction, joined in order; the API takes it as text only, so a
        system message carrying images is refused rather than sent without
        them. Every other message is sent in order, assistant turns in the
        model role. A system message after a non-system message, a role
        "tool" message and an assistant message carrying tool_calls are
        refused (AbstractChatModel._checked_messages): the adapter declares
        no tool_results, since the API pairs a function response only with
        a function call it issued itself.

        Returns:
            The system instruction (None when no system message) and the
            list of Content objects in conversation order.

        Raises:
            ConfigurationError: When the role contract is broken, a system
                message carries images, or an image's format cannot be
                identified.
        """
        self._checked_messages(messages)
        self._refuse_images_without_vision(messages)
        system_parts: List[str] = []
        contents: List[Any] = []
        for msg in messages:
            if msg.role == "system":
                if msg.images:
                    raise ConfigurationError(
                        f"{type(self).__name__} cannot carry images on a system "
                        "message: the API's system instruction is text only. "
                        "Send the images on a user message."
                    )
                system_parts.append(msg.content or "")
                continue
            # The role check leaves only user and assistant turns here.
            role = "model" if msg.role == "assistant" else "user"
            parts: List[Any] = []
            text = msg.content or ""
            if text or not msg.images:
                parts.append(genai_types.Part.from_text(text=text))
            for image in msg.images:
                parts.append(self._image_part(image))
            contents.append(genai_types.Content(role=role, parts=parts))
        system_instruction = "\n\n".join(system_parts) if system_parts else None
        return system_instruction, contents

    def _generation_config(
        self, system_instruction: Optional[str], kwargs: Dict[str, Any]
    ) -> Any:
        """Build the request config from the call's generation options.

        Raises:
            ConfigurationError: When an option is outside GENERATION_OPTIONS
                (a name the class does not let a call set, such as the
                SDK's transport options) or its value is one the API
                rejects.
        """
        # The call's options override the construction-time defaults key by
        # key, after both have been aliased and checked; a call's stop
        # sequences add to the construction ones.
        options = self._merged_option_layers(
            self.options,
            self._generation_names(dict(kwargs)),
            stop_name="stop_sequences",
        )
        if system_instruction is not None:
            options["system_instruction"] = system_instruction
        try:
            return genai_types.GenerateContentConfig(**options)
        except Exception as exc:  # noqa: BLE001 - the SDK validates the options
            raise ConfigurationError(
                f"{type(self).__name__} cannot send a generation option: "
                f"{exception_text(exc)}"
            ) from exc

    def _request(
        self,
        messages: List[Message],
        kwargs: Dict[str, Any],
        schema: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """The keyword arguments of one generate_content call.

        kwargs are the call's checked options with its response_schema
        popped (_call_response_schema); a schema is sent as
        response_json_schema with response_mime_type application/json.

        Raises:
            ConfigurationError: When a call names a response_schema beside a
                response_mime_type other than application/json.
        """
        options = dict(kwargs)
        if schema is not None:
            mime = options.get("response_mime_type", "application/json")
            if mime != "application/json":
                raise ConfigurationError(
                    f"{type(self).__name__} sends a response_schema as JSON; a "
                    "call naming one sets no response_mime_type but "
                    "application/json."
                )
            options["response_json_schema"] = prepared_schema(schema, GEMINI).schema
            options["response_mime_type"] = "application/json"
        system_instruction, contents = self._prepare_messages(messages)
        return {
            "model": self.model_name,
            "contents": contents,
            "config": self._generation_config(system_instruction, options),
        }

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
        return Message(role="assistant", content=text, usage=usage)

    def _degraded(self, exc: Exception) -> DegradedResponse:
        return DegradedResponse.classify(
            exc, provider="gemini", status_code=_status_code_of(exc)
        )

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Invoke the model synchronously; the SDK-native timeout bounds the call.

        Raises:
            DegradedResponse: when the Gemini client raises, the original
                exception chained; MALFORMED_RESPONSE, carrying the usage
                the response reports, when it carries no candidate.
        """
        self._check_context_window_usage(messages)
        self._enforce_model_capability()
        kwargs = self._checked_call_options(kwargs)
        schema = self._call_response_schema(kwargs)
        request = self._request(messages, kwargs, schema)
        with self._invocation(messages) as call:
            self._emit_request(
                messages, _payload_roles(request), response_schema=schema
            )
            try:
                response = self.client.models.generate_content(**request)
            except Exception as e:
                raise self._degraded(e) from e
            return call.completed(self._reply(response))

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Invoke the model with the async client.

        Raises:
            DegradedResponse: when the Gemini client raises, the original
                exception chained; MALFORMED_RESPONSE, carrying the usage
                the response reports, when it carries no candidate.
        """
        self._check_context_window_usage(messages)
        self._enforce_model_capability()
        kwargs = self._checked_call_options(kwargs)
        schema = self._call_response_schema(kwargs)
        request = self._request(messages, kwargs, schema)

        async def _call() -> Message:
            try:
                response = await self.client.aio.models.generate_content(**request)
            except Exception as e:
                raise self._degraded(e) from e
            return self._reply(response)

        async with self._invocation(messages) as call:
            self._emit_request(
                messages, _payload_roles(request), response_schema=schema
            )
            return call.completed(await self._resilience.invoke_async(_call))

    def _chunk(self, response: Any) -> Tuple[str, Optional[Usage]]:
        """One stream chunk's text and the usage record it reports.

        The counts on a chunk are cumulative and the terminal chunk carries
        the finish reason, so the last usage record read is the stream's;
        the stream yields it on its last chunk. A mid-stream chunk whose
        counts changed is also yielded as a partial on a content-less
        chunk (stream_partial_usage), so a stream that fails before its end
        is charged what the provider counted.
        """
        return _text_of(response) or "", usage_from_gemini_response(response)

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        """
        Stream the response synchronously; the SDK-native timeout bounds
        each read, so a stalled stream raises a typed TIMEOUT.

        Raises:
            DegradedResponse: when the Gemini client raises, rather than
                yielding an error chunk.
        """
        self._enforce_model_capability()
        kwargs = self._checked_call_options(kwargs)
        schema = self._call_response_schema(kwargs)
        request = self._request(messages, kwargs, schema)
        self._emit_request(messages, _payload_roles(request), response_schema=schema)
        usage: Optional[Usage] = None
        partial: Optional[Usage] = None
        try:
            for chunk in self.client.models.generate_content_stream(**request):
                text, reported = self._chunk(chunk)
                usage = reported if reported is not None else usage
                if text:
                    yield Message(role="assistant", content=text)
                counted = stream_partial_usage(reported, partial)
                if counted is not None:
                    partial = counted
                    yield Message(role="assistant", content="", usage=counted)
        except Exception as e:
            raise self._degraded(e) from e
        if usage is not None:
            yield Message(role="assistant", content="", usage=usage)

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        """
        Stream the response asynchronously.

        Raises:
            DegradedResponse: when the Gemini client raises, rather than
                yielding an error chunk.
        """
        self._enforce_model_capability()
        kwargs = self._checked_call_options(kwargs)
        schema = self._call_response_schema(kwargs)
        request = self._request(messages, kwargs, schema)
        self._emit_request(messages, _payload_roles(request), response_schema=schema)

        async def _call() -> AsyncIterator[Message]:
            usage: Optional[Usage] = None
            partial: Optional[Usage] = None
            try:
                stream = await self.client.aio.models.generate_content_stream(**request)
                async for chunk in stream:
                    text, reported = self._chunk(chunk)
                    usage = reported if reported is not None else usage
                    if text:
                        yield Message(role="assistant", content=text)
                    counted = stream_partial_usage(reported, partial)
                    if counted is not None:
                        partial = counted
                        yield Message(role="assistant", content="", usage=counted)
            except Exception as e:
                raise self._degraded(e) from e
            if usage is not None:
                yield Message(role="assistant", content="", usage=usage)

        async for msg in self._resilience.stream_async(_call):
            yield msg

    def control_token_texts(self) -> frozenset[str]:
        """An empty set: the wire carries each role as structure, never as text.

        Gemini's API sends each role as a structured field, so no message text
        can spell a turn marker.
        """
        return frozenset()

    def get_model_capabilities(self) -> ModelCapabilities:
        """Describe the model's known capabilities.

        Gemini models are natively multimodal, so vision is declared and
        the payload path carries images. guaranteed_concurrent_calls is 100,
        the connection pool google-genai's client gives the synchronous calls.
        """
        return ModelCapabilities(
            streaming=True,
            tool_calling=False,
            vision=True,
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
            # The synchronous calls share google-genai's httpx client on httpx's
            # default pool of 100 connections; the asynchronous calls are uncapped.
            guaranteed_concurrent_calls=100,
        )
