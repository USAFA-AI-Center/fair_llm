# <NOT_REVIEWED>
"""The model adapter for local Hugging Face transformer models.

Supports full-precision and 4-bit quantized loading (via bitsandbytes),
streaming output, alias-based model lookup, chat-template prompt formatting
(a plain role: content transcript only for a tokenizer with no chat template;
a template that refuses the conversation is a typed error). ChatModel, which
drives it, does the rest.
"""

import asyncio
import concurrent.futures
import importlib.util
import json
import os
import time
from contextlib import aclosing
from threading import Event, Lock, Thread
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    cast,
)

if TYPE_CHECKING:
    import torch

    TORCH_INSTALLED = True
else:
    try:
        import torch

        TORCH_INSTALLED = True
    except ImportError:
        torch = None
        TORCH_INSTALLED = False

if TYPE_CHECKING:
    import transformers
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        GenerationConfig,
        pipeline,
    )

    TRANSFORMERS_INSTALLED = True
else:
    try:
        import transformers
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            GenerationConfig,
            pipeline,
        )

        TRANSFORMERS_INSTALLED = True
    except ImportError:
        transformers = None
        AutoModelForCausalLM = None
        AutoTokenizer = None
        pipeline = None
        BitsAndBytesConfig = None
        GenerationConfig = None
        TRANSFORMERS_INSTALLED = False

from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.events import ChatTemplateFallbackEvent, ChatTemplateFallbackReason
from fairlib.core.interfaces.model_adapter import AbstractModelAdapter
from fairlib.core.json_utils import plain_data
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exception_text,
    exception_type_name,
    optional_int,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.message import Message, Usage
from fairlib.core.model_events import (
    ModelEvent,
    ModelFinished,
    ModelRequest,
    PreparedRequest,
    RenderedPrompt,
    TextDelta,
)
from fairlib.core.types import ModelCapabilities, ModelDescription
from fairlib.modules.mal.resilience import Resilience
from fairlib.modules.mal.schema_dialects import (
    GRAMMAR,
    prepared_schema,
    schema_refusal,
)
from fairlib.modules.mal.usage_mapping import finished_usage, usage_from_local_counts

if TYPE_CHECKING:
    import xgrammar

# Whether the optional grammar backend (fair-llm[grammar]) is installed:
# with it the adapter declares response_schema. It is imported at the first
# call that carries a schema, so loading the adapter never pays its import.
GRAMMAR_INSTALLED = importlib.util.find_spec("xgrammar") is not None

# The byte ceiling of the compiled grammars one adapter keeps; a schema is
# compiled once per tokenizer while it stays under it.
_GRAMMAR_CACHE_BYTES = 64 * 1024 * 1024

logger = get_logger(__name__)


class _StopOnEvent:
    """Cooperatively stop transformers generation when a consumer leaves."""

    def __init__(self, event: Event) -> None:
        self.event = event

    def __call__(
        self, input_ids: Any = None, scores: Any = None, **_kwargs: Any
    ) -> Any:
        done = self.event.is_set()
        # StoppingCriteriaList ORs BoolTensors; tolerate mocked (None) ids in tests.
        if TORCH_INSTALLED and hasattr(input_ids, "shape"):
            return torch.full(
                (input_ids.shape[0],),
                done,
                device=getattr(input_ids, "device", "cpu"),
                dtype=torch.bool,
            )
        return done


class _GeneratedLength:
    """Record the length of the sequence generate is building; never stops it.

    Run as a stopping criterion, it is called after each generation step with
    the ids so far, so its last reading is the prompt plus every generated id,
    including one the decoded reply later drops (a trailing whitespace token),
    and the last id generated (an end-of-sequence id when the model stopped on
    its own).
    """

    def __init__(self) -> None:
        self.length: Optional[int] = None
        self.last_id: Optional[int] = None

    def __call__(
        self, input_ids: Any = None, scores: Any = None, **_kwargs: Any
    ) -> Any:
        shape = getattr(input_ids, "shape", None)
        if shape is not None:
            self.length = optional_int(shape[-1])
            try:
                self.last_id = optional_int(int(input_ids[0][-1]))
            except Exception:  # noqa: BLE001 - the id tensor is plugin data
                self.last_id = None
        # StoppingCriteriaList ORs BoolTensors; False keeps every row going.
        if TORCH_INSTALLED and shape is not None:
            return torch.full(
                (shape[0],),
                False,
                device=getattr(input_ids, "device", "cpu"),
                dtype=torch.bool,
            )
        return False


def _start_stream_worker(
    model: Any,
    inputs: Dict[str, Any],
    generation_args: Dict[str, Any],
    streamer: Any,
) -> Tuple[Thread, Event, "concurrent.futures.Future[None]"]:
    """Start generation with cancellation and exception handoff.

    The returned future holds the exception generate raised, set by the
    worker thread; it is never resolved otherwise, so a done future is a
    failed generation.
    """
    stop = Event()
    existing = generation_args.get("stopping_criteria") or ()
    generation_args["stopping_criteria"] = transformers.StoppingCriteriaList(
        [*existing, _StopOnEvent(stop)]
    )
    outcome: "concurrent.futures.Future[None]" = concurrent.futures.Future()

    def generate(**worker_args: Any) -> None:
        try:
            model.generate(**inputs, **worker_args)
        except BaseException as exc:  # noqa: BLE001 - hand off to the consumer
            # BaseException is deliberate: KeyboardInterrupt/SystemExit from a
            # worker are re-raised raw at the consumer; only Exception becomes
            # DegradedResponse. Worker threads do not receive real interrupts.
            outcome.set_exception(exc)
            try:
                streamer.end()
            except Exception as end_exc:
                logger.debug(
                    "streamer.end() after generate failure: %s",
                    exception_type_name(end_exc),
                )

    # Non-daemon: process exit waits if generate is stuck; callers must
    # serialize and observe is_alive after a bounded join.
    thread = Thread(target=generate, kwargs=generation_args, daemon=False)
    thread.start()
    return thread, stop, outcome


# Short aliases for popular models.
MODEL_REGISTRY = {
    # Dolphin models
    "dolphin3-llama32-3b": "cognitivecomputations/Dolphin3.0-Llama3.2-3B",
    "dolphin3-llama31-8b": "cognitivecomputations/Dolphin3.0-Llama3.1-8B",
    "dolphin3-qwen25-0.5b": "cognitivecomputations/Dolphin3.0-Qwen2.5-0.5B",
    "dolphin3-qwen25-3b": "cognitivecomputations/Dolphin3.0-Qwen2.5-3b",
    "dolphin27-mixtral-8x7b": "cognitivecomputations/dolphin-2.7-mixtral-8x7b",
    # Mistral and Mixtral
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.1",
    "mistral-8b": "mistralai/Ministral-8B-Instruct-2410",
    "mistral-nemo": "mistralai/Mistral-Nemo-Instruct-2407",
    "openhermes": "teknium/OpenHermes-2.5-Mistral-7B",
    "nous": "NousResearch/Nous-Hermes-2-Mixtral-8x7B-DPO",
    # Tiny and fast models
    "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "phi": "microsoft/phi-2",
    "phi4-mini-r": "microsoft/Phi-4-mini-reasoning",
    "phi4": "microsoft/phi-4",
    # LLaMA 2 and 3
    "llama2-7b": "meta-llama/Llama-2-7b-chat-hf",
    "llama2-13b": "meta-llama/Llama-2-13b-chat-hf",
    "llama3-8b": "meta-llama/Meta-Llama-3-8B-Instruct",
    "llama3-70b": "meta-llama/Llama-3.3-70B-Instruct",
    # Zephyr, RedPajama, DeepSeek
    "zephyr": "HuggingFaceH4/zephyr-7b-beta",
    "redpajama": "togethercomputer/RedPajama-INCITE-Chat-3B-v1",
    "deepseek-coder": "deepseek-ai/deepseek-coder-6.7b-instruct",
    # Reka R1 family
    "reka-r1": "reka-ai/R1",
    "reka-mini": "reka-ai/R1-Mini",
    # Qwen 2.5
    "qwen25-7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen25-14b": "Qwen/Qwen2.5-14B-Instruct",
    "qwen25-coder-7b": "Qwen/Qwen2.5-Coder-7B-Instruct",
    # Qwen 3
    "qwen3-coder-30b": "Qwen/Qwen3-Coder-30B-A3B-Instruct",
    # Gemma 2 and 3
    "gemma": "google/gemma-7b-it",
    "gemma2-9b": "google/gemma-2-9b-it",
    "gemma3-12b": "google/gemma-3-12b-it",
    # Other models
    "openchat": "openchat/openchat-3.5-1210",
}

# What a call that names none of them generates with.
_DEFAULT_MAX_NEW_TOKENS = 2048
_SAMPLING_DEFAULTS: Dict[str, Any] = {"temperature": 0.7, "top_p": 0.9}

# The neutral option names transformers reads only while sampling; greedy
# decoding has no use for them and warns when a generate call carries them.
_SAMPLING_OPTIONS = ("temperature", "top_k", "top_p")

# The value of each sampling field that transformers treats as unset under
# greedy decoding. generate fills a field the call leaves unset from the
# model's own generation defaults, which often carry sampling values, so a
# greedy call sets every one of these explicitly to keep them out.
_GREEDY_NEUTRAL_SAMPLING: Dict[str, Any] = {
    "temperature": 1.0,
    "top_k": 50,
    "top_p": 1.0,
    "typical_p": 1.0,
    "epsilon_cutoff": 0.0,
    "eta_cutoff": 0.0,
}


def _stop_strings(value: Any) -> Tuple[str, ...]:
    """The stop strings of a generation call; the option rule already checked the shape."""
    if value is None:
        return ()
    if type(value) is str:
        return (value,)
    return tuple(value)


def _cut_at_stop(text: str, stops: Sequence[str]) -> Tuple[str, bool]:
    """The text before the first stop string it contains, and whether one was found."""
    positions = [text.find(stop) for stop in stops]
    found = [position for position in positions if position >= 0]
    if not found:
        return text, False
    return text[: min(found)], True


def _decode_options(tokenizer: Any) -> Dict[str, bool]:
    """The tokenizer's own clean_up_tokenization_spaces, for every decode here.

    The text-generation pipeline decodes with clean_up_tokenization_spaces
    set to True unless told otherwise, overriding a tokenizer that sets it to
    False (Qwen2.5 does), and the cleanup rewrites code: ' ' in text becomes
    '' in text and a != b becomes a!= b. Every decode passes the tokenizer's
    own setting, so the pipeline and the streamers agree with it. A tokenizer
    that states no such setting leaves the library default in place.
    """
    setting = getattr(tokenizer, "clean_up_tokenization_spaces", None)
    if exact_isinstance(setting, bool):
        return {"clean_up_tokenization_spaces": setting}
    return {}


class _StopStrings:
    """Stop generation at the first stop string.

    The transformers criterion walks the tokenizer's vocabulary as it is built, so
    it is built at its first call, on the thread running generate.
    """

    def __init__(self, tokenizer: Any, stops: Sequence[str]) -> None:
        self._tokenizer = tokenizer
        self.stops = tuple(stops)
        self._criterion: Any = None

    def __call__(self, input_ids: Any = None, scores: Any = None, **kwargs: Any) -> Any:
        if self._criterion is None:
            self._criterion = transformers.StopStringCriteria(
                tokenizer=self._tokenizer, stop_strings=list(self.stops)
            )
        return self._criterion(input_ids, scores, **kwargs)


class _StopCutter:
    """Cut streamed text before the first stop string, across chunk boundaries.

    Text that could still be the start of a stop string is held back until
    the next chunk decides it; after a stop string nothing more is released.
    """

    def __init__(self, stops: Sequence[str]) -> None:
        self._stops = tuple(stops)
        self._held = ""
        self.stopped = False

    def feed(self, text: str) -> str:
        if self.stopped or not self._stops:
            return "" if self.stopped else text
        self._held += text
        cut, found = _cut_at_stop(self._held, self._stops)
        if found:
            self.stopped = True
            self._held = ""
            return cut
        # The last keep characters could still begin a stop string; when
        # less than that is held, nothing is released yet.
        keep = max(len(stop) for stop in self._stops) - 1
        cut_at = max(0, len(self._held) - keep)
        release, self._held = self._held[:cut_at], self._held[cut_at:]
        return release

    def flush(self) -> str:
        held, self._held = ("" if self.stopped else self._held), ""
        return held


# The paired tool turn rendered once at load: an assistant turn carrying one
# tool call and the tool turn that answers it by the same id. The id is nine
# alphanumerics, the form the strictest shipped templates require, and the
# arguments are a mapping, the tool-call entry shape fairlib sends.
_PROBE_CALL_ID = "fairprobe"
_PROBE_TOOL_NAME = "fairlib_probe"
_PROBE_RESULT = "fairlib-probe-result"
_TOOL_TURN_PROBE: Tuple[Dict[str, Any], ...] = (
    {"role": "user", "content": "fairlib-probe-request"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": _PROBE_CALL_ID,
                "type": "function",
                "function": {"name": _PROBE_TOOL_NAME, "arguments": {"x": 1}},
            }
        ],
    },
    {
        "role": "tool",
        "content": _PROBE_RESULT,
        "tool_call_id": _PROBE_CALL_ID,
        "name": _PROBE_TOOL_NAME,
    },
)


# A chat template's error text can echo the conversation, so a refusal or a
# log line carries at most this many of its characters.
_TEMPLATE_ERROR_CHARS = 500


def _renders_paired_tool_turn(tokenizer: Any) -> bool:
    """Whether the tokenizer's chat template renders a paired tool turn in position.

    True only when the template renders the probe and the tool content lands
    after the rendered call. A tokenizer with no chat template, a template
    that refuses the probe, and a render that is not a str all read as
    False: the model then refuses native tool turns on the typed channel.
    """
    if getattr(tokenizer, "chat_template", None) is None:
        return False
    try:
        text = tokenizer.apply_chat_template(
            [dict(entry) for entry in _TOOL_TURN_PROBE],
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception as exc:  # noqa: BLE001 - a template that refuses the probe declares False
        logger.info(
            "the chat template refused the paired tool-turn probe (%s: %s); "
            "the model declares tool_results False",
            exception_type_name(exc),
            bounded(exception_text(exc), _TEMPLATE_ERROR_CHARS),
        )
        return False
    if type(text) is not str:
        return False
    call = text.find(_PROBE_TOOL_NAME)
    return call >= 0 and text.find(_PROBE_RESULT, call) > call


def _tokenizer_control_texts(tokenizer: Any) -> frozenset[str]:
    """The control-token texts a tokenizer's own data names.

    Its special tokens and every added token marked special, always; the
    other added tokens (whitespace-only ones aside) whose text the chat
    template names, since apply_chat_template formats every prompt with
    it; and every such added token when the tokenizer has no template text
    the adapter can read (no template, whose transcript names none of them,
    or one that is neither a str nor a mapping of named str templates). A
    tokenizer attribute of another shape contributes nothing.
    """
    texts: set[str] = set()
    special = getattr(tokenizer, "all_special_tokens", None)
    if type(special) is list or type(special) is tuple:
        texts.update(text for text in special if type(text) is str and text.strip())
    plain: List[str] = []
    added = getattr(tokenizer, "added_tokens_decoder", None)
    if type(added) is dict:
        for token in added.values():
            content = getattr(token, "content", None)
            if type(content) is not str or not content.strip():
                continue
            if getattr(token, "special", False) is True:
                texts.add(content)
            else:
                plain.append(content)
    template = getattr(tokenizer, "chat_template", None)
    if type(template) is dict:
        template = "\n".join(text for text in template.values() if type(text) is str)
    if type(template) is str:
        texts.update(text for text in plain if text in template)
    else:
        texts.update(plain)
    return frozenset(texts)


def _template_turns(messages: Sequence[Message]) -> List[Dict[str, Any]]:
    """Each message as a dict of its populated fields, as a chat template reads it.

    Chat templates are strict: unexpected keys such as metadata, or None-valued
    fields, break rendering or leak into the prompt. A tool_calls entry reaches
    the template as a plain dict with its arguments as a mapping, only on an
    assistant message, and tool_call_id rides only on a role "tool" message.
    """
    turns = []
    for msg in messages:
        turn: Dict[str, Any] = {"role": msg.role, "content": msg.text or ""}
        if msg.name:
            turn["name"] = msg.name
        if msg.role == "assistant" and msg.tool_calls:
            turn["tool_calls"] = [plain_data(call) for call in msg.tool_calls]
        if msg.role == "tool" and msg.tool_call_id:
            turn["tool_call_id"] = msg.tool_call_id
        turns.append(turn)
    return turns


class HuggingFaceAdapter(AbstractModelAdapter):
    """Adapter for local HuggingFace causal language models.

    Pass it to ChatModel: ChatModel(HuggingFaceAdapter("qwen25-7b")). A generation
    default is ChatModel's options; a call that names no budget gets 2048 new
    tokens and, while sampling, temperature 0.7 and top_p 0.9.

    do_sample is the decoding mode, set at construction. Under greedy decoding the
    adapter does not declare temperature, top_k or top_p, so a call naming one is
    refused.

    With the optional grammar backend installed (fair-llm[grammar]) the
    adapter declares response_schema: a call's schema, in the grammar
    dialect (fairlib.modules.mal.schema_dialects), is compiled once per
    tokenizer into a grammar (cached under a fixed byte ceiling, with no
    free whitespace) and each call gets a fresh logits processor that lets
    the model write only replies the schema takes. Without it the adapter
    does not declare the option, and a call naming it is refused typed.
    """

    # transformers' own output budget, which spells the neutral max_tokens.
    provider_option_names = frozenset({"max_new_tokens"})
    provider_option_aliases = MappingProxyType({"max_new_tokens": "max_tokens"})

    def __init__(
        self,
        model_name: str = "dolphin3-llama32-3b",
        quantized: bool = False,
        auth_token: Optional[str] = None,
        revision: Optional[str] = None,
        *,
        do_sample: bool = True,
        timeout: Optional[float] = None,
        verbose: bool = True,
        batch_size: Optional[int] = None,
        device_map: Any = "auto",
        dtype: Any = "auto",
        trust_remote_code: Optional[bool] = None,
    ):
        """
        Args:
            model_name: An alias of MODEL_REGISTRY or a Hugging Face repository.
            quantized: Load in 4 bits through bitsandbytes.
            auth_token: Hugging Face token for the load; read from HF_TOKEN or
                HUGGING_FACE_HUB_TOKEN when omitted. Nothing keeps it after the load.
            revision: The repository revision to load.
            do_sample: Sample when True, decode greedily when False.
            timeout: Wall-clock deadline in seconds per generation and per wait
                for the model; None means no deadline.
            verbose: Log the load and its failures.
            batch_size: Passed to the text-generation pipeline when given.
            device_map: Where the weights go, as from_pretrained takes it.
            dtype: The weights' dtype, as from_pretrained takes it.
            trust_remote_code: Passed to from_pretrained when given. Only for a
                source you trust: it runs Python from the model repository.

        Raises:
            ConfigurationError: If do_sample is not a bool, or timeout is zero,
                negative, NaN, or non-numeric.
            MissingExtraError: If torch or transformers is not installed.
            DegradedResponse: If the tokenizer, the model or the pipeline fails
                to load.
        """
        if type(do_sample) is not bool:
            raise ConfigurationError(
                f"HuggingFaceAdapter do_sample must be a bool, got {type_name(do_sample)}."
            )
        self._do_sample = do_sample

        self.model_name = MODEL_REGISTRY.get(model_name.lower(), model_name)
        self.verbose = verbose
        # None means no generation deadline; zero, negative, or NaN raise
        # ConfigurationError.
        self.timeout = Resilience.normalize_timeout(timeout)

        # HF_TOKEN is the env var huggingface_hub reads; HUGGING_FACE_HUB_TOKEN
        # is the older name and remains accepted.
        token = (
            auth_token or os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        )

        if not TORCH_INSTALLED or not TRANSFORMERS_INSTALLED:
            from fairlib.core.optional_deps import missing_extra_error

            if not TORCH_INSTALLED:
                missing_extra_error(
                    extra="local",
                    purpose="HuggingFaceAdapter (torch)",
                    package="torch",
                )
            missing_extra_error(
                extra="local",
                purpose="HuggingFaceAdapter (transformers)",
                package="transformers",
            )

        if self.verbose:
            logger.info(
                "Loading HuggingFace model: %s (quantized=%s)",
                self.model_name,
                quantized,
            )

        loading_args: Dict[str, Any] = {}
        if token:
            loading_args["token"] = token
        if revision is not None:
            loading_args["revision"] = revision
        if trust_remote_code is not None:
            loading_args["trust_remote_code"] = trust_remote_code

        self.tokenizer = self._load_tokenizer(loading_args)
        # Decided here by rendering the paired tool-turn probe.
        self._tool_results = _renders_paired_tool_turn(self.tokenizer)

        model_kwargs = {"device_map": device_map, **loading_args}

        if quantized:
            # BitsAndBytesConfig requires a concrete torch.dtype, not "auto"
            compute_dtype = dtype if isinstance(dtype, torch.dtype) else torch.float16
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=compute_dtype
            )
        else:
            model_kwargs["dtype"] = dtype

        # sdpa selects PyTorch's fused attention kernel.
        model_kwargs.setdefault("attn_implementation", "sdpa")

        self.model = self._load_model(model_kwargs)

        # Some FP8 checkpoints keep Float8 weights on GPUs without native FP8
        # support, which crashes later forward passes with a dtype mismatch.
        self._reconcile_model_dtypes()

        pipeline_options: Dict[str, Any] = (
            {} if batch_size is None else {"batch_size": batch_size}
        )
        try:
            self.generator = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                **pipeline_options,
            )
        except Exception as e:
            self._log_and_raise(
                f"Failed to create text-generation pipeline for '{self.model_name}': {exception_text(e)}\n\n"
                "The model and tokenizer loaded successfully, but the generation pipeline "
                "could not be initialized. Possible causes:\n"
                "  - The model may not be a causal (text-generation) model. Models like\n"
                "    BERT, T5, or BART use different architectures and are not supported\n"
                "    by this adapter.\n"
                "  - A version mismatch between 'transformers' and 'torch'. Try:\n"
                "      pip install --upgrade transformers torch",
                cause=e,
            )

        # One generate at a time per adapter; a cancelled stream that outlives
        # its join must not overlap a second generate on the same model.
        self._generation_lock = Lock()
        self._active_generation_thread: Optional[Thread] = None
        # Built at the first constrained call (_grammar_compiler).
        self._compiler: Optional["xgrammar.GrammarCompiler"] = None
        # Read from the tokenizer at the first request.
        self._control_texts: Optional[frozenset[str]] = None

    def _lock_wait_timeout(self) -> DegradedResponse:
        """TIMEOUT refusal when the generation lock cannot be claimed in time."""
        return DegradedResponse.for_kind(
            DegradedResponse.Kind.TIMEOUT,
            "huggingface generation lock wait exceeded timeout; "
            "refusing concurrent generate on this adapter",
            provider="huggingface",
        )

    def _claim_generation(self, cancel: Optional[Event] = None) -> bool:
        """Serialize generate; refuse if a prior cancel left a live worker.

        Returns True if the caller holds _generation_lock. When cancel is set
        mid-wait (a stream's cancellation), returns False and never leaves the
        lock held: if this thread wins the lock after cancel, it releases.

        When self.timeout is set, acquire and any stale-worker join share one
        deadline; contention or a still-live stale worker raises the same
        TIMEOUT DegradedResponse. timeout=None keeps a no-deadline wait (a whole
        reply) or cancel-slice polling (a stream), with a 1s stale join.
        """
        deadline = (
            None if self.timeout is None else time.monotonic() + float(self.timeout)
        )
        # Short slices so a cancelled stream's waiter can stop waiting promptly.
        slice_s = 0.05

        while True:
            if cancel is not None and cancel.is_set():
                return False

            if cancel is None:
                if deadline is None:
                    self._generation_lock.acquire()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not self._generation_lock.acquire(
                        timeout=remaining
                    ):
                        raise self._lock_wait_timeout()
                break

            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise self._lock_wait_timeout()
                wait = min(slice_s, remaining)
            else:
                wait = slice_s
            if self._generation_lock.acquire(timeout=wait):
                break

        if cancel is not None and cancel.is_set():
            self._generation_lock.release()
            return False

        stale = self._active_generation_thread
        if stale is not None and stale.is_alive():
            # Share the claim deadline; do not stack a second full timeout.
            if deadline is None:
                join_timeout = 1.0
            else:
                join_timeout = max(deadline - time.monotonic(), 0.0)
            stale.join(timeout=join_timeout)
            if stale.is_alive():
                self._generation_lock.release()
                raise DegradedResponse.for_kind(
                    DegradedResponse.Kind.TIMEOUT,
                    "huggingface generation still running after cancel; "
                    "refusing concurrent generate on this adapter",
                    provider="huggingface",
                )
        self._active_generation_thread = None
        return True

    def _release_generation(self) -> None:
        """Drop the generation lock; safe if claim never succeeded."""
        try:
            self._generation_lock.release()
        except RuntimeError:
            pass

    def _join_stream_worker(self, thread: Thread, stop: Event) -> None:
        """Signal stop, join with timeout, and record a stuck worker."""
        stop.set()
        thread.join(timeout=self.timeout or 1.0)
        if thread.is_alive():
            logger.warning(
                "HuggingFace stream worker still alive after join timeout "
                "(model=%s); subsequent generate on this adapter is refused "
                "until the worker exits",
                self.model_name,
            )
            self._active_generation_thread = thread
        else:
            self._active_generation_thread = None

    async def _await_off_loop(
        self,
        fn: Callable[..., Any],
        /,
        *args: Any,
        on_cancel: Optional[Callable[[], None]] = None,
        on_abandoned: Optional[Callable[[Any], None]] = None,
    ) -> Any:
        """Run fn in the executor; cancel never drops the thread's result.

        The executor future is only awaited through asyncio.shield, and the
        coroutine keeps listening until the pool work finishes. A cancel that
        arrives after a claim has already returned True releases the lock
        before CancelledError propagates. Repeated cancels during a join hop
        still wait for bookkeeping. When cancel was seen, CancelledError wins
        over any exception the thread later raises (the thread has already
        cleaned up its own lock state).
        """
        loop = asyncio.get_running_loop()
        inner = loop.run_in_executor(None, fn, *args)
        cancelled = False
        while not inner.done():
            try:
                await asyncio.shield(inner)
            except asyncio.CancelledError:
                cancelled = True
                if on_cancel is not None:
                    on_cancel()
            except Exception:
                # Pool work finished with an error; handle via result() below.
                break
        if cancelled:
            try:
                result = inner.result()
            except Exception:
                result = None
            if on_abandoned is not None:
                on_abandoned(result)
            raise asyncio.CancelledError()
        return inner.result()

    async def _aclaim_generation(self) -> None:
        """Claim off the loop; cancel abandons wait without stranding the lock."""
        cancel = Event()

        def release_if_claimed(result: Any) -> None:
            if result is True:
                self._release_generation()

        await self._await_off_loop(
            self._claim_generation,
            cancel,
            on_cancel=cancel.set,
            on_abandoned=release_if_claimed,
        )

    async def _arun_generation_thread(
        self, fn: Callable[..., Any], /, *args: Any
    ) -> Any:
        """Run bound join/claim work in a thread; cancel still waits for finish."""
        return await self._await_off_loop(fn, *args)

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter=type(self).__name__,
            model_name=self.model_name,
            provider="huggingface",
            adapter_kwargs={"do_sample": self._do_sample},
        )

    def network_egress(self) -> Sequence[Tuple[str, int]]:
        """Empty: the model runs in this process and a call opens no connection."""
        return ()

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        """Why the grammar backend cannot constrain a reply to schema.

        Without the backend installed the adapter does not declare
        response_schema and answers so; with it, the grammar dialect judges.
        """
        if not GRAMMAR_INSTALLED:
            return super().response_schema_refusal(schema)
        return schema_refusal(schema, GRAMMAR)

    def _grammar_compiler(self) -> "xgrammar.GrammarCompiler":
        """The adapter's grammar compiler over its tokenizer, built once.

        Its cache keeps each compiled schema under _GRAMMAR_CACHE_BYTES, so a
        schema a planner sends on every call compiles once. The compiler's
        vocabulary is the model's (_vocabulary_size).

        Raises:
            ConfigurationError: When the model's vocabulary size cannot be
                read, or the grammar backend cannot be built over the
                tokenizer (a backend version the adapter does not read).
        """
        compiler = self._compiler
        if compiler is None:
            vocab_size = self._vocabulary_size()
            try:
                import xgrammar

                info = xgrammar.TokenizerInfo.from_huggingface(
                    self.tokenizer, vocab_size=vocab_size
                )
                compiler = xgrammar.GrammarCompiler(
                    info, cache_limit_bytes=_GRAMMAR_CACHE_BYTES
                )
            except Exception as exc:  # noqa: BLE001 - the backend is third-party code
                raise ConfigurationError(
                    f"{type(self).__name__} could not build the grammar backend "
                    f"over its tokenizer: {exception_type_name(exc)}: "
                    f"{exception_text(exc)}"
                ) from exc
            self._compiler = compiler
        return compiler

    def _vocabulary_size(self) -> int:
        """The model's vocabulary size: its config's, its text config's, or its output embedding's rows.

        The grammar mask must cover every token the model can write, so the
        size is read from the model, never guessed from the tokenizer.

        Raises:
            ConfigurationError: When none of them gives a positive int.
        """
        model = getattr(self, "model", None)
        config = getattr(model, "config", None)
        candidates = [getattr(config, "vocab_size", None)]
        text_config = getattr(config, "get_text_config", None)
        if callable(text_config):
            try:
                candidates.append(getattr(text_config(), "vocab_size", None))
            except Exception:  # noqa: BLE001 - a config is model code
                pass
        embeddings = getattr(model, "get_output_embeddings", None)
        if callable(embeddings):
            try:
                weight = getattr(embeddings(), "weight", None)
                candidates.append(int(getattr(weight, "shape")[0]))
            except Exception:  # noqa: BLE001 - a model without a weight shape
                pass
        for size in candidates:
            if type(size) is int and size > 0:
                return size
        raise ConfigurationError(
            f"{type(self).__name__} cannot read the model's vocabulary size, so "
            "it cannot build a grammar for response_schema."
        )

    def _schema_processors(self, schema: Optional[Mapping[str, Any]]) -> Any:
        """A fresh logits processor list that constrains one generation to schema.

        schema is the one prepare sends, in the grammar dialect. None when the
        call carries no schema. The compiled grammar is shared through the
        compiler's cache; the processor holds one generation's matcher state, so
        it is never reused across calls.

        Raises:
            ConfigurationError: When the grammar backend cannot compile the
                schema the dialect sends.
        """
        if schema is None:
            return None
        try:
            from xgrammar.contrib.hf import LogitsProcessor
        except Exception as exc:  # noqa: BLE001 - the backend is third-party code
            raise ConfigurationError(
                f"{type(self).__name__} could not load the grammar logits "
                f"processor: {exception_type_name(exc)}: {exception_text(exc)}"
            ) from exc

        sent = json.dumps(schema)
        try:
            compiled = self._grammar_compiler().compile_json_schema(
                sent, any_whitespace=False
            )
        except Exception as exc:  # noqa: BLE001 - the backend is third-party code
            raise ConfigurationError(
                f"{type(self).__name__} could not compile the response_schema "
                f"grammar: {exception_type_name(exc)}: {exception_text(exc)}"
            ) from exc
        return transformers.LogitsProcessorList([LogitsProcessor(compiled)])

    def _log_and_raise(self, msg: str, cause=None):
        """Log the message when verbose and raise a typed error.

        An ImportError-family cause re-raises as ImportError, because a
        missing dependency is a setup problem rather than a provider
        degradation. Any other cause raises DegradedResponse with the kind
        classified from the cause.

        NameError is excluded from the import family because it usually
        signals a library bug rather than a missing package.
        """
        if self.verbose:
            logger.error("[HuggingFaceAdapter] %s", msg)
        if cause is not None:
            if exact_isinstance(cause, (ImportError, ModuleNotFoundError)):
                raise ImportError(msg) from cause
            # Classify the cause for kind/policy, but keep the friendly msg.
            classified = DegradedResponse.classify(cause, provider="huggingface")
            raise DegradedResponse.for_kind(
                classified.kind,
                msg,
                provider="huggingface",
                raw_output=classified.raw_output,
                retry_after=classified.retry_after,
                status_code=classified.status_code,
            ) from cause
        raise DegradedResponse.for_kind(
            DegradedResponse.Kind.UNKNOWN,
            msg,
            provider="huggingface",
        )

    def _load_tokenizer(self, loading_args: dict):
        """Load tokenizer with student-friendly error messages."""
        try:
            return AutoTokenizer.from_pretrained(self.model_name, **loading_args)
        except ValueError as e:
            if "trust_remote_code" in exception_text(e).lower():
                self._log_and_raise(
                    f"The model '{self.model_name}' requires custom code to load its tokenizer.\n\n"
                    "This model ships with custom Python code that must be explicitly trusted.\n"
                    "If you trust this model's source, pass trust_remote_code=True:\n"
                    "    HuggingFaceAdapter('model-name', trust_remote_code=True)\n\n"
                    "WARNING: Only do this for models from sources you trust - "
                    "trust_remote_code runs arbitrary Python from the model repo.",
                    cause=e,
                )
            self._log_and_raise(
                f"Failed to load tokenizer for '{self.model_name}': {exception_text(e)}",
                cause=e,
            )
        except OSError as e:
            err = exception_text(e).lower()
            if "gated repo" in err or "401" in err:
                self._log_and_raise(
                    f"The model '{self.model_name}' is a gated model that requires access approval.\n\n"
                    "Steps to fix:\n"
                    "  1. Go to https://huggingface.co/{model} and accept the license agreement\n"
                    "  2. Create an access token at https://huggingface.co/settings/tokens\n"
                    "  3. Set the token: export HF_TOKEN=your_token_here\n"
                    "     Or pass it directly: HuggingFaceAdapter('model', auth_token='your_token')".format(
                        model=self.model_name
                    ),
                    cause=e,
                )
            if "404" in err or "not found" in err:
                self._log_and_raise(
                    f"Model '{self.model_name}' was not found on HuggingFace Hub.\n\n"
                    "Double-check the model name for typos. You can search for models at:\n"
                    "  https://huggingface.co/models\n\n"
                    "Common format: 'organization/model-name' (e.g., 'meta-llama/Llama-3-8B-Instruct')",
                    cause=e,
                )
            self._log_and_raise(
                f"Failed to download tokenizer for '{self.model_name}': {exception_text(e)}\n\n"
                "Check your internet connection and try again. If you are behind a firewall\n"
                "or proxy, ensure HuggingFace Hub (huggingface.co) is accessible.",
                cause=e,
            )
        except Exception as e:
            self._log_and_raise(
                f"Unexpected error loading tokenizer for '{self.model_name}': {exception_text(e)}",
                cause=e,
            )

    def _load_model(self, model_kwargs: dict):
        """Load model with student-friendly error messages."""
        try:
            return AutoModelForCausalLM.from_pretrained(self.model_name, **model_kwargs)
        except (ImportError, NameError, ModuleNotFoundError) as e:
            self._log_and_raise(
                f"Failed to load '{self.model_name}': {exception_text(e)}\n\n"
                "This usually means the model requires a quantization library that is "
                "not installed. Common fixes:\n"
                "  - GPTQ models:  pip install optimum auto-gptq\n"
                "  - AWQ models:   pip install autoawq\n"
                "  - GGUF models:  use llama-cpp-python instead of this adapter\n"
                "If the model is not quantized, check that 'torch' and 'transformers' "
                "are up to date.",
                cause=e,
            )
        except RuntimeError as e:
            err = exception_text(e).lower()
            if "cuda out of memory" in err or (
                "cuda" in err and "out of memory" in err
            ):
                self._log_and_raise(
                    f"GPU out of memory while loading '{self.model_name}'.\n\n"
                    "The model is too large for your available GPU memory. Try:\n"
                    "  1. Use a quantized model: HuggingFaceAdapter('model', quantized=True)\n"
                    "  2. Use a smaller model (e.g., a 3B or 7B parameter variant)\n"
                    "  3. Free GPU memory: check what's using your GPU with 'nvidia-smi'\n"
                    "  4. If on a shared machine, wait for other jobs to finish",
                    cause=e,
                )
            self._log_and_raise(
                f"Failed to load model '{self.model_name}': {exception_text(e)}",
                cause=e,
            )
        except ValueError as e:
            if "trust_remote_code" in exception_text(e).lower():
                self._log_and_raise(
                    f"The model '{self.model_name}' requires custom code to load.\n\n"
                    "This model ships with custom Python code that must be explicitly trusted.\n"
                    "If you trust this model's source, pass trust_remote_code=True:\n"
                    "    HuggingFaceAdapter('model-name', trust_remote_code=True)\n\n"
                    "WARNING: Only do this for models from sources you trust - "
                    "trust_remote_code runs arbitrary Python from the model repo.",
                    cause=e,
                )
            self._log_and_raise(
                f"Failed to load model '{self.model_name}': {exception_text(e)}",
                cause=e,
            )
        except OSError as e:
            err = exception_text(e).lower()
            if "gated repo" in err or "401" in err:
                self._log_and_raise(
                    f"The model '{self.model_name}' is a gated model that requires access approval.\n\n"
                    "Steps to fix:\n"
                    "  1. Go to https://huggingface.co/{model} and accept the license agreement\n"
                    "  2. Create an access token at https://huggingface.co/settings/tokens\n"
                    "  3. Set the token: export HF_TOKEN=your_token_here\n"
                    "     Or pass it directly: HuggingFaceAdapter('model', auth_token='your_token')".format(
                        model=self.model_name
                    ),
                    cause=e,
                )
            if "404" in err or "not found" in err:
                self._log_and_raise(
                    f"Model '{self.model_name}' was not found on HuggingFace Hub.\n\n"
                    "Double-check the model name for typos. You can search for models at:\n"
                    "  https://huggingface.co/models\n\n"
                    "If you're trying to load a non-causal model (like BERT, T5, or BART),\n"
                    "note that this adapter only supports causal (text-generation) models.",
                    cause=e,
                )
            self._log_and_raise(
                f"Failed to download model '{self.model_name}': {exception_text(e)}\n\n"
                "Check your internet connection and try again. If you are behind a firewall\n"
                "or proxy, ensure HuggingFace Hub (huggingface.co) is accessible.",
                cause=e,
            )
        except Exception as e:
            self._log_and_raise(
                f"Unexpected error loading model '{self.model_name}': {exception_text(e)}",
                cause=e,
            )

    def _reconcile_model_dtypes(self):
        """
        Cast any remaining Float8 parameters to the model's dominant non-FP8 dtype.

        FP8 checkpoints loaded on GPUs without native FP8 support (compute
        capability below 8.9) can keep Float8 weights despite transformers'
        auto-dequantization. Casting per parameter preserves device
        placement under device_map="auto".
        """
        fp8_params = []
        dtype_counts: Dict[str, int] = {}

        for name, param in self.model.named_parameters():
            dtype_str = str(param.dtype)
            dtype_counts[dtype_str] = dtype_counts.get(dtype_str, 0) + 1
            if "float8" in dtype_str:
                fp8_params.append((name, param))

        if not fp8_params:
            return

        # Pick the most common non-FP8 dtype as cast target (usually bfloat16)
        non_fp8 = {k: v for k, v in dtype_counts.items() if "float8" not in k}
        if non_fp8:
            target_name = max(non_fp8, key=lambda dtype_name: non_fp8[dtype_name])
            # Map the string back to a torch dtype
            target_dtype = next(
                p.dtype for p in self.model.parameters() if str(p.dtype) == target_name
            )
        else:
            target_dtype = torch.bfloat16

        if self.verbose:
            logger.warning(
                "Detected %s FP8 parameter(s) incompatible with this GPU. "
                "Casting to %s. This may increase memory usage.",
                len(fp8_params),
                target_dtype,
            )

        for name, param in fp8_params:
            param.data = param.data.to(dtype=target_dtype)

    def control_token_texts(self) -> frozenset[str]:
        """The tokenizer's control-token texts (see _tokenizer_control_texts), read once."""
        if self._control_texts is None:
            self._control_texts = _tokenizer_control_texts(self.tokenizer)
        return self._control_texts

    def prepare(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
        """The rendered prompt and the generation arguments, as one plain dict.

        The chat template is CPU only, so the prompt is rendered here. A budget
        or sampling value the call does not name takes the adapter's default.
        Under greedy decoding every sampling field takes its neutral value, which
        keeps the model's own generation defaults from being merged into the call.

        Raises:
            ConfigurationError: When the chat template refuses the conversation.
        """
        options = dict(request.options)
        stops = list(_stop_strings(options.pop("stop", None)))
        budget = options.pop("max_tokens", _DEFAULT_MAX_NEW_TOKENS)
        sampling = _SAMPLING_DEFAULTS if self._do_sample else _GREEDY_NEUTRAL_SAMPLING
        prompt, used_chat_template = self._format_prompt(request.messages)
        schema = request.response_schema
        fallback = None
        if not used_chat_template:
            fallback = {
                "reason": ChatTemplateFallbackReason.NO_CHAT_TEMPLATE.value,
                "request_digest": request.request_digest,
            }
        return PreparedRequest(
            {
                "prompt": prompt,
                # The template's text already carries the special tokens; the
                # plain transcript needs them added.
                "add_special_tokens": not used_chat_template,
                "generation": {
                    "do_sample": self._do_sample,
                    "max_new_tokens": budget,
                    **sampling,
                    **options,
                },
                "stop": stops,
                "schema": (
                    None if schema is None else prepared_schema(schema, GRAMMAR).schema
                ),
                "stream": stream,
                "capture": request.capture,
                "template_fallback": fallback,
            },
            tuple(message.role for message in request.messages),
        )

    def _format_prompt(self, messages: Sequence[Message]) -> Tuple[str, bool]:
        """
        Render messages to a prompt string with the tokenizer's chat template.

        apply_chat_template may return a BatchEncoding instead of a
        str; that case is decoded back to text. A tokenizer with no chat
        template (a chat_template of None; a dict of named templates is a
        template) gets a plain role: content transcript; a template that
        refuses the conversation is a typed error, never a transcript.

        Returns:
            (prompt_text, used_chat_template).

        Raises:
            ConfigurationError: When the chat template refuses the conversation
                (its own message is carried).
        """
        turns = _template_turns(messages)
        if getattr(self.tokenizer, "chat_template", None) is None:
            return (
                "\n".join(f"{turn['role']}: {turn['content']}" for turn in turns),
                False,
            )
        try:
            templated = self.tokenizer.apply_chat_template(
                turns, tokenize=False, add_generation_prompt=True
            )
        except Exception as exc:
            raise ConfigurationError(
                f"{type(self).__name__}: the chat template of {self.model_name!r} "
                "refused the conversation: "
                f"{bounded(exception_text(exc), _TEMPLATE_ERROR_CHARS)}"
            ) from exc
        if isinstance(templated, str):
            return templated, True
        if hasattr(templated, "input_ids"):
            return (
                self.tokenizer.decode(
                    templated.input_ids[0],
                    skip_special_tokens=False,
                    **_decode_options(self.tokenizer),
                ),
                True,
            )
        return str(templated), True

    def _is_oom_error(self, e: Exception) -> bool:
        """Check if an exception is a CUDA out-of-memory error."""
        if hasattr(torch, "cuda") and hasattr(torch.cuda, "OutOfMemoryError"):
            if exact_isinstance(e, torch.cuda.OutOfMemoryError):
                return True
        return (
            exact_isinstance(e, RuntimeError)
            and "cuda out of memory" in exception_text(e).lower()
        )

    def _degraded(self, e: Exception, *, phase: str) -> DegradedResponse:
        """Build the typed DegradedResponse for a failed inference.

        Out-of-memory failures classify as RESOURCE_EXHAUSTED, which shares
        CONTEXT_LENGTH's recovery policy: not retryable as-is, recoverable
        by compressing history. Everything else goes through
        DegradedResponse.classify.
        """
        if self._is_oom_error(e):
            return DegradedResponse.for_kind(
                DegradedResponse.Kind.RESOURCE_EXHAUSTED,
                f"GPU out of memory during {phase} with '{self.model_name}'. "
                "Try reducing max_new_tokens, shortening conversation history, "
                "or using a quantized/smaller model.",
                provider="huggingface",
                raw_output=exception_text(e),
            )
        return DegradedResponse.classify(e, provider="huggingface")

    async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
        """Run the one generation the payload states.

        A stream arrives through AsyncTextIteratorStreamer. A call that does not
        stream runs off the loop and yields one TextDelta and the finish. Neither
        yields a UsageDelta: a local model bills nothing, so only the finish holds
        the usage.

        Raises:
            ConfigurationError: When the grammar backend cannot serve the schema.
            DegradedResponse: When generation fails, or waits past timeout for
                the model or a stream's next chunk.
        """
        prepared = cast(Dict[str, Any], payload)
        if prepared["capture"]:
            yield RenderedPrompt(prepared["prompt"])
        fallback = prepared["template_fallback"]
        if fallback is not None:
            yield ChatTemplateFallbackEvent(
                model_name=self.model_name,
                provider="huggingface",
                request_digest=fallback["request_digest"],
                reason=ChatTemplateFallbackReason(fallback["reason"]),
            )
        if prepared["stream"]:
            async with aclosing(self._stream(prepared)) as events:
                async for event in events:
                    yield event
            return
        reply = await asyncio.to_thread(self._whole_reply, prepared)
        if reply.text:
            yield TextDelta(reply.text)
        yield ModelFinished(reply)

    def _whole_reply(self, prepared: Mapping[str, Any]) -> Message:
        """Run the pipeline once, on the calling thread, and build the reply and its usage.

        return_full_text=False makes the pipeline return only the completion,
        which stays correct when the tokenizer re-encodes the prompt differently.
        Local inference has no transport to cancel, so the wall-clock bound
        is transformers' cooperative max_time deadline.
        """
        self._claim_generation()
        try:
            try:
                processors = self._schema_processors(prepared["schema"])
                stops = prepared["stop"]
                prompt_string = prepared["prompt"]
                observed = _GeneratedLength()
                criteria: List[Any] = [observed]
                if stops:
                    criteria.append(_StopStrings(self.tokenizer, stops))
                stopping_criteria = transformers.StoppingCriteriaList(criteria)
                generation = dict(prepared["generation"])
                if self.timeout is not None:
                    generation["max_time"] = self.timeout
                call_args: Dict[str, Any] = {
                    "return_full_text": False,
                    "add_special_tokens": prepared["add_special_tokens"],
                    "stopping_criteria": stopping_criteria,
                    **_decode_options(self.tokenizer),
                }
                if processors is not None:
                    call_args["logits_processor"] = processors
                call_args["generation_config"] = GenerationConfig(
                    **generation, max_length=None
                )
                result = self.generator(prompt_string, **call_args)
                # A stop string ends the reply before it: generation stops
                # just after the string, so the text is cut at its start.
                assistant_reply, stopped = _cut_at_stop(
                    result[0]["generated_text"], stops
                )
                return Message.assistant(
                    assistant_reply.strip(),
                    usage=self._usage_of(prepared, observed, stopped),
                )
            except ConfigurationError:
                # A grammar the backend cannot serve is the caller's to fix, not
                # a degradation of this provider.
                raise
            except DegradedResponse:
                raise
            except Exception as e:
                raise self._degraded(e, phase="inference") from e
        finally:
            self._release_generation()

    async def _stream(
        self, prepared: Mapping[str, Any]
    ) -> AsyncGenerator[ModelEvent, None]:
        """The events of one stream, while a worker thread runs generate.

        The claim and the worker's join run in a thread pool, so calls waiting
        for the model wait off the event loop. Two cooperative deadlines bound
        this path: max_time stops generate from inside its loop, and the
        streamer's timeout raises when no chunk arrives in time.
        """
        await self._aclaim_generation()
        try:
            try:
                from transformers import AsyncTextIteratorStreamer

                # The grammar compiles, and the tensors are built, off the loop.
                processors = await asyncio.to_thread(
                    self._schema_processors, prepared["schema"]
                )
                inputs = await asyncio.to_thread(self._model_inputs, prepared)
                # skip_special_tokens keeps streamed text identical to the
                # whole reply, which strips specials when decoding.
                async_streamer = AsyncTextIteratorStreamer(
                    self.tokenizer,
                    skip_prompt=True,
                    skip_special_tokens=True,
                    timeout=self.timeout,
                    **_decode_options(self.tokenizer),
                )
                stops = prepared["stop"]
                cutter = _StopCutter(stops)
                generation_args = dict(prepared["generation"])
                if self.timeout is not None:
                    generation_args["max_time"] = self.timeout
                if processors is not None:
                    generation_args["logits_processor"] = processors
                generation_args["streamer"] = async_streamer
                observed = _GeneratedLength()
                generation_args["stopping_criteria"] = [observed] + (
                    [_StopStrings(self.tokenizer, stops)] if stops else []
                )

                thread, stop, outcome = _start_stream_worker(
                    self.model, inputs, generation_args, async_streamer
                )
                try:
                    async for text_chunk in async_streamer:
                        text = cutter.feed(text_chunk) if text_chunk else ""
                        if text:
                            yield TextDelta(text)
                    tail = cutter.flush()
                    if tail:
                        yield TextDelta(tail)
                finally:
                    # Transformers cancel is cooperative; a bounded join and
                    # is_alive tracking avoid a second overlapping generate when
                    # a backend kernel ignores StoppingCriteria. Shielded: cancel
                    # must not unlock before the join's bookkeeping.
                    await self._arun_generation_thread(
                        self._join_stream_worker, thread, stop
                    )
                failure = outcome.exception() if outcome.done() else None
                if failure is not None:
                    raise failure
                yield ModelFinished(
                    Message.assistant(""),
                    self._usage_of(prepared, observed, cutter.stopped),
                )
            except asyncio.TimeoutError as e:
                raise DegradedResponse.for_kind(
                    DegradedResponse.Kind.TIMEOUT,
                    f"huggingface stream produced no chunk within {self.timeout}s",
                    provider="huggingface",
                ) from e
            except ConfigurationError:
                # A grammar the backend cannot serve is the caller's to fix, not
                # a degradation of this provider.
                raise
            except DegradedResponse:
                raise
            except Exception as e:
                raise self._degraded(e, phase="streaming") from e
        finally:
            self._release_generation()

    def _model_inputs(self, prepared: Mapping[str, Any]) -> Any:
        """The prompt as tensors on the model's device."""
        return self.tokenizer(
            prepared["prompt"],
            return_tensors="pt",
            add_special_tokens=prepared["add_special_tokens"],
        ).to(self.model.device)

    def _usage_of(
        self,
        prepared: Mapping[str, Any],
        observed: "_GeneratedLength",
        stopped: bool,
    ) -> Usage:
        """The Usage of a finished reply.

        The generation tokenizes the prompt this same way, so the completion is
        the observed sequence minus this length: counted in generated ids, never
        by re-tokenizing the reply, which can drop a trailing whitespace token or
        merge tokens and would report a reply cut at the budget as STOP.
        """
        prompt_tokens = self._token_count(
            prepared["prompt"], add_special_tokens=prepared["add_special_tokens"]
        )
        completion_tokens = (
            observed.length - prompt_tokens
            if observed.length is not None and prompt_tokens is not None
            else None
        )
        return finished_usage(
            usage_from_local_counts(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                max_new_tokens=prepared["generation"]["max_new_tokens"],
                model=self.model_name,
                ended_on_its_own=stopped
                or (
                    observed.last_id is not None and observed.last_id in self._end_ids()
                ),
            )
        )

    def _end_ids(self) -> frozenset[int]:
        """The ids that end a reply: the tokenizer's and the model's end-of-sequence ids."""
        ids: set[int] = set()
        model = getattr(self.generator, "model", None)
        config = getattr(model, "generation_config", None)
        for value in (
            getattr(self.tokenizer, "eos_token_id", None),
            getattr(config, "eos_token_id", None),
        ):
            for item in value if isinstance(value, (list, tuple)) else (value,):
                if exact_isinstance(item, int):
                    ids.add(item)
        return frozenset(ids)

    def _token_count(self, text: str, *, add_special_tokens: bool) -> Optional[int]:
        """Count text with the model's own tokenizer; None when it cannot count.

        Usage is best-effort telemetry: a tokenizer that fails to encode
        the text leaves the count absent rather than failing the reply
        that was already generated.
        """
        try:
            return len(
                self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
            )
        except Exception:  # noqa: BLE001 - the tokenizer is plugin code
            return None

    def estimate_token_count(self, text: str) -> int:
        """Count tokens with the model's own tokenizer."""
        return len(self.tokenizer.encode(text))

    def get_model_capabilities(self) -> ModelCapabilities:
        """Describe the loaded model's capabilities.

        guaranteed_concurrent_calls is 1: one generation runs at a time per
        instance, and a call that waits past its timeout is a TIMEOUT.
        The context window is the smaller of the tokenizer's advertised
        length and the model config's positional limit, or None when
        neither is a sane value.
        """
        # transformers reads the sampling names only while do_sample is on,
        # so a greedy adapter carries the output budget alone and refuses
        # the rest on the typed channel.
        # response_schema is declared while the grammar backend is installed.
        generation_options = frozenset(
            {
                "max_tokens",
                "stop",
                *(_SAMPLING_OPTIONS if self._do_sample else ()),
                *(("response_schema",) if GRAMMAR_INSTALLED else ()),
            }
        )

        # Some tokenizers advertise a scaled context (such as YaRN) that is
        # not active by default; max_position_embeddings is the hard limit,
        # so the smaller of the two wins.
        tokenizer_max = getattr(self.tokenizer, "model_max_length", None)
        model_config = getattr(self.model, "config", None)
        config_max = getattr(model_config, "max_position_embeddings", None)

        # Only a value whose type is exactly int (never a bool or another
        # int subclass, which the record refuses) inside the sane range counts.
        candidates = [
            v
            for v in (tokenizer_max, config_max)
            if type(v) is int and 0 < v < 10_000_000
        ]
        return ModelCapabilities(
            streaming=True,
            tool_calling=False,
            vision=False,
            input_media=frozenset(),
            max_context_window=min(candidates) if candidates else None,
            # transformers has no stop, seed or penalty field on the
            # generation config.
            generation_options=generation_options,
            tool_results=self._tool_results,
            # The stop criterion is fairlib's own and takes any number.
            max_stop_sequences=None,
            # One generation runs at a time per instance (_generation_lock).
            guaranteed_concurrent_calls=1,
        )
