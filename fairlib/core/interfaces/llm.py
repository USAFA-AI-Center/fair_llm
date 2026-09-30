"""
Abstract interfaces for language models in the Model Abstraction Layer.

AbstractLanguageModel covers text-completion models (text in, text out).
AbstractChatModel covers chat models that operate on a structured list of
messages and is the primary interface for agentic workflows.
"""

import abc
import unicodedata
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    AsyncIterator,
    Dict,
    Generator,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    TypeGuard,
)

from fairlib.core.budget import CostBudget, require_cost_budget
from fairlib.core.errors import ConfigurationError
from fairlib.core.events import FairlibEvent, ModelRequestEvent
from fairlib.core.generation_options import (
    GENERATION_OPTION_NAMES,
    canonical_option_names,
    option_name_labels,
)
from fairlib.core.limits import (
    bounded,
    exact_str,
    exception_text,
    exception_type_name,
    limit,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.model_invocation import (
    ModelIdentity,
    ModelInvocation,
    request_digest,
    resolve_model_identity,
)
from fairlib.core.security_context import enforce_model_capability_for_llm

if TYPE_CHECKING:
    from fairlib.core.interfaces.event_bus import AbstractEventBus

from ..message import ROLE_VOCABULARY, Message, Role, tool_turn_violation

logger = get_logger(__name__)


@dataclass(frozen=True)
class ModelDescription:
    """Serializable model identity for agent config export."""

    adapter: str
    model_name: str
    provider: str
    adapter_kwargs: Dict[str, Any]


_CAPABILITY_FLAGS = ("streaming", "tool_calling", "vision", "tool_results")


def _is_role(name: str) -> TypeGuard[Role]:
    """Whether name is one of fairlib's Role names."""
    return name in ROLE_VOCABULARY


def _normalize_option_key(key: str) -> str:
    """Collapse user spellings (apiKey, api-key, api.key) to one alphanumeric token."""
    return "".join(
        ch for ch in unicodedata.normalize("NFKC", key).casefold() if ch.isalnum()
    )


_CREDENTIAL_OPTION_KEYS = frozenset(
    {
        "apikey",
        "authorization",
        "authtoken",
        "accesstoken",
        "bearer",
        "bearertoken",
        "cookie",
        "credentials",
        "credential",
        "hmackey",
        "proxyauthorization",
        "refreshtoken",
        "secret",
        "secretkey",
        "signingkey",
        "privatekey",
        "password",
        "passwd",
        "token",
        "auth",
    }
)
# Unambiguous credential tokens matched anywhere in the normalized key.
_CREDENTIAL_OPTION_TOKENS = (
    "secret",
    "password",
    "passwd",
    "apikey",
    "authorization",
    "credential",
)
_CREDENTIAL_OPTION_SUFFIXES = (
    "apikey",
    "authorization",
    "credentials",
    "credential",
    "password",
    "passwd",
    "token",
    "secretkey",
    "privatekey",
    "auth",
)
# Output / JSON schemas describe field names; they do not carry field values.
# Skipping the key skips the whole subtree (including nested credential-named
# values under a schema), so schema field names like properties.api_key stay
# exportable while a top-level authorization header is still refused.
_CREDENTIAL_OPTION_SKIP_KEYS = frozenset(
    {"responseschema", "responsejsonschema", "jsonschema", "schema"}
)
_MAX_OPTION_DEPTH = 64
_MAX_OPTION_NODES = 10_000


def _credential_option_path(
    value: object,
    path: str = "options",
    stack: Optional[set[int]] = None,
    done: Optional[set[int]] = None,
    *,
    depth: int = 0,
    nodes: Optional[list] = None,
) -> Optional[str]:
    """Return the first nested option path whose key names a credential."""
    if type(value) not in {dict, list, tuple, str, int, float, bool, type(None)}:
        raise ConfigurationError(
            f"Persisted model option {path!r} must use plain JSON-compatible values."
        )
    if depth > _MAX_OPTION_DEPTH:
        raise ConfigurationError(
            f"Persisted model option {path!r} exceeds nesting depth {_MAX_OPTION_DEPTH}."
        )
    if stack is None:
        stack = set()
    if done is None:
        done = set()
    if nodes is None:
        nodes = [0]
    if type(value) is dict:
        oid = id(value)
        if oid in stack:
            raise ConfigurationError(f"Persisted model option {path!r} is cyclic.")
        if oid in done:
            return None
        stack.add(oid)
        nodes[0] += 1
        if nodes[0] > _MAX_OPTION_NODES:
            stack.remove(oid)
            raise ConfigurationError(
                f"Persisted model option {path!r} exceeds {_MAX_OPTION_NODES} nodes."
            )
        try:
            for key, nested in value.items():
                if type(key) is not str:
                    raise ConfigurationError(
                        f"Persisted model option {path!r} must use exact string keys."
                    )
                nested_path = f"{path}.{key}"
                normalized = _normalize_option_key(key)
                if normalized in _CREDENTIAL_OPTION_SKIP_KEYS:
                    # Schema subtrees hold field names, not secret values.
                    continue
                if (
                    normalized in _CREDENTIAL_OPTION_KEYS
                    or any(token in normalized for token in _CREDENTIAL_OPTION_TOKENS)
                    or any(
                        normalized.endswith(suffix)
                        for suffix in _CREDENTIAL_OPTION_SUFFIXES
                    )
                ):
                    return nested_path
                found = _credential_option_path(
                    nested,
                    nested_path,
                    stack,
                    done,
                    depth=depth + 1,
                    nodes=nodes,
                )
                if found is not None:
                    return found
        finally:
            stack.remove(oid)
            done.add(oid)
    elif type(value) is list or type(value) is tuple:
        oid = id(value)
        if oid in stack:
            raise ConfigurationError(f"Persisted model option {path!r} is cyclic.")
        if oid in done:
            return None
        stack.add(oid)
        nodes[0] += 1
        if nodes[0] > _MAX_OPTION_NODES:
            stack.remove(oid)
            raise ConfigurationError(
                f"Persisted model option {path!r} exceeds {_MAX_OPTION_NODES} nodes."
            )
        try:
            for index, nested in enumerate(value):
                found = _credential_option_path(
                    nested,
                    f"{path}[{index}]",
                    stack,
                    done,
                    depth=depth + 1,
                    nodes=nodes,
                )
                if found is not None:
                    return found
        finally:
            stack.remove(oid)
            done.add(oid)
    return None


@dataclass(frozen=True)
class ModelCapabilities:
    """What a chat model can do, declared by its adapter in provider-neutral terms.

    Every field is required, so an adapter states the whole vocabulary and
    a consumer branches on the record without knowing which provider it
    holds. streaming is whether stream and astream deliver the reply as it
    is generated rather than in one piece; tool_calling whether the
    provider takes native tool definitions; vision whether the payload
    path carries a message's images; max_context_window the model's
    context length in tokens, or None when the adapter cannot know it;
    generation_options the provider-neutral generation option names the
    adapter carries to the provider (a subset of GENERATION_OPTION_NAMES).

    tool_results is whether the model carries a native tool-result turn.
    True means a role "tool" message whose tool_call_id equals the id of a
    tool_calls entry on the nearest preceding assistant message (with only
    role "tool" messages between them) reaches the provider as its
    tool-result turn in position, after that assistant turn rendered with
    its calls. False means the model refuses a role "tool" message and an
    assistant message carrying tool_calls: such a message is never dropped
    and never sent as text. The field has no default, so an adapter decides
    it. A value may settle at the model's first call (a local server whose
    template is read then), so a caller reads the record for each decision
    and never caches it.

    A value of the wrong type, a window that is not a positive int, or an
    option name outside the neutral vocabulary is refused with
    ConfigurationError at construction; an unknown field is refused by the
    dataclass itself. Each field must be exactly its declared type (a
    subclass is refused), so the record never runs a value's own methods
    while it is checked or rendered.
    """

    streaming: bool
    tool_calling: bool
    vision: bool
    max_context_window: Optional[int]
    generation_options: frozenset[str]
    tool_results: bool

    def __post_init__(self) -> None:
        for name in _CAPABILITY_FLAGS:
            value = getattr(self, name)
            if type(value) is not bool:
                raise ConfigurationError(
                    f"ModelCapabilities.{name} must be a bool, got {type_name(value)}"
                )
        window = self.max_context_window
        if window is not None and type(window) is not int:
            raise ConfigurationError(
                "ModelCapabilities.max_context_window must be a positive int or "
                f"None, got {type_name(window)}"
            )
        # The magnitude is read through int's own bit_length, as optional_int
        # does, so a window a later render could not format is refused here;
        # the refusal names the size, never the value, for the same reason.
        if window is not None and (window <= 0 or int.bit_length(window) > 64):
            raise ConfigurationError(
                "ModelCapabilities.max_context_window must be a positive int of "
                f"at most 64 bits or None, got a {int.bit_length(window)}-bit "
                f"{'negative' if window < 0 else 'non-negative'} int"
            )
        options = self.generation_options
        if type(options) is not frozenset:
            raise ConfigurationError(
                "ModelCapabilities.generation_options must be a frozenset of "
                f"str, got {type_name(options)}"
            )
        unknown = [
            name
            for name in options
            if type(name) is not str or name not in GENERATION_OPTION_NAMES
        ]
        if unknown:
            raise ConfigurationError(
                "ModelCapabilities.generation_options names outside the neutral "
                f"vocabulary ({', '.join(sorted(GENERATION_OPTION_NAMES))}): "
                f"{option_name_labels(unknown)}"
            )


class AbstractLanguageModel(abc.ABC):
    """
    An abstract interface for a text-completion language model: a single
    string prompt in, a single string completion out.
    """

    @abc.abstractmethod
    def invoke(self, prompt: str, **kwargs: Any) -> str:
        """Makes a single, synchronous call to the language model."""
        ...

    @abc.abstractmethod
    async def ainvoke(self, prompt: str, **kwargs: Any) -> str:
        """Makes a single, asynchronous call to the language model."""
        ...

    @abc.abstractmethod
    def stream(self, prompt: str, **kwargs: Any) -> Generator[str, None, None]:
        """
        Creates a synchronous generator that streams chunks of the model's response.
        """
        ...

    @abc.abstractmethod
    def astream(self, prompt: str, **kwargs: Any) -> AsyncGenerator[str, None]:
        """
        Creates an asynchronous generator that streams chunks of the model's response.

        Declared as a plain method returning the generator; an implementation
        written as an async generator (async def with yield) conforms, and
        callers iterate the result with async for rather than awaiting it.
        """
        ...


class AbstractChatModel(abc.ABC):
    """
    An abstract interface for a chat-based language model.

    This is the primary interface for building agents. It operates on a list
    of Message objects carrying conversational history and roles (system,
    user, assistant, tool).

    Message roles: an implementation sends the messages as given. The
    leading run of system messages is the system instruction, and a system
    message after any non-system message is refused with ConfigurationError
    naming its index, never moved, merged or sent in place; a role outside
    the Role vocabulary is refused the same way. Every entry checks this
    through _checked_messages before any transport call (conformance checks
    message_order_delivery and non_leading_system_refusal).

    Tool turns: a model whose capabilities declare tool_results True carries
    a role "tool" message only when its tool_call_id equals the id of a
    tool_calls entry on the nearest preceding assistant message, and sends
    it as the provider's tool-result turn in position after that assistant
    turn rendered with its calls; a tool_calls entry is the mapping
    {"id": str, "type": "function", "function": {"name": str, "arguments":
    mapping}}, converted to the provider's wire shape by the adapter. A
    model that declares False refuses every role "tool" message and every
    assistant message carrying tool_calls. Both are checked by
    _checked_messages through tool_turn_violation (conformance check
    tool_result_handling). Adjacent same-role turns, a history ending on an
    assistant turn and an assistant call left unanswered are not refused by
    the check; the provider or the template refuses them, typed.

    Every input-side refusal (role, tool turn, the capability gate of
    _enforce_model_capability, the options of _checked_call_options, the
    images of _refuse_images_without_vision) runs on each of invoke,
    ainvoke, stream and astream, and a refused request reaches no transport
    and publishes no ModelRequestEvent (conformance checks each refusal on
    every entry).

    Every call an implementation sends is observable on the bound bus: one
    ModelRequestEvent (published through _emit_request, after the provider
    payload is built) carries the role sequence the provider receives, and
    one-shot calls also emit one ModelInvocationEvent (through _invocation)
    carrying the accounting; the two share request_digest.
    """

    @abc.abstractmethod
    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Makes a single, synchronous call to the chat model with a list of messages.

        Args:
            messages: A list of Message objects representing the conversation.
            **kwargs: Provider-specific options, e.g., temperature, top_p.
                max_tokens is the provider-neutral output budget:
                every implementation honors it under that one name,
                aliasing it onto its own request where the provider
                spells it differently. An implementation that ignores
                it silently breaks the agent's length-retry policy.

        Returns:
            A single Message object containing the assistant's complete response.

        Raises:
            DegradedResponse: when the provider call fails. Carries the
                classification (kind) and recovery policy (retryable,
                should_compress, retry_after) so callers react to typed
                fields, never to error prose.
        """
        ...

    @abc.abstractmethod
    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """
        Makes a single, asynchronous call to the chat model with a list of messages.

        Args:
            messages: A list of Message objects representing the conversation.
            **kwargs: Provider-specific options, e.g., temperature, top_p.
                max_tokens is the provider-neutral output budget:
                every implementation honors it under that one name,
                aliasing it onto its own request where the provider
                spells it differently. An implementation that ignores
                it silently breaks the agent's length-retry policy.

        Returns:
            A single Message object containing the assistant's complete response.

        Raises:
            DegradedResponse: when the provider call fails (see invoke).
        """
        ...

    @abc.abstractmethod
    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        """
        Creates a synchronous iterator that streams chunks of the model's response.

        Each yielded item is a Message object so content can be built up
        incrementally. Yielded chunks are response content only: provider
        failures raise rather than appearing as an error-prose chunk spliced
        into the stream.

        Args:
            messages: A list of Message objects representing the conversation.
            **kwargs: Provider-specific options, e.g., temperature, top_p.
                max_tokens is the provider-neutral output budget:
                every implementation honors it under that one name,
                aliasing it onto its own request where the provider
                spells it differently. An implementation that ignores
                it silently breaks the agent's length-retry policy.

        Yields:
            Message objects representing chunks of the response.

        Raises:
            DegradedResponse: when the provider call fails, before or during
                iteration. Consumers that render streams wrap iteration in a
                try/except rather than expecting an error message chunk.
        """
        ...

    @abc.abstractmethod
    def astream(self, messages: List[Message], **kwargs: Any) -> AsyncIterator[Message]:
        """
        Creates an asynchronous iterator that streams chunks of the model's response.

        Declared as a plain method returning the iterator; an implementation
        written as an async generator (async def with yield) conforms, and
        callers iterate the result with async for rather than awaiting it.
        An async generator raises its failures at the first __anext__, not at
        the call.

        Args:
            messages: A list of Message objects representing the conversation.
            **kwargs: Provider-specific options, e.g., temperature, top_p.
                max_tokens is the provider-neutral output budget:
                every implementation honors it under that one name,
                aliasing it onto its own request where the provider
                spells it differently. An implementation that ignores
                it silently breaks the agent's length-retry policy.

        Yields:
            Message objects representing chunks of the response.

        Raises:
            DegradedResponse: when the provider call fails, before or
                during iteration (see stream).
        """
        ...

    @abc.abstractmethod
    def get_model_capabilities(self) -> ModelCapabilities:
        """Return the model's capabilities as a ModelCapabilities record.

        The framework and its consumers branch on the record (streaming,
        tool_calling, vision, max_context_window, generation_options), never
        on the provider behind it. Every adapter declares the whole
        vocabulary; the record refuses a partial or ill-typed declaration.
        """
        ...

    @abc.abstractmethod
    def describe_config(self) -> ModelDescription:
        """Return serializable model identity and generation kwargs for export."""
        ...

    provider_option_names: frozenset[str] = frozenset()
    """The provider-specific option names this adapter accepts.

    A call option or a constructor options entry is either a neutral
    generation option the model declares in its capabilities or one of these
    names. The empty default accepts no provider name, so an adapter declares
    every provider-specific name it passes through; a transport setting
    (headers, a request body, a base URL, a timeout) is never one of them.
    """

    def estimate_token_count(self, text: str) -> int:
        """
        Estimates the number of tokens in a text string.

        The default heuristic is len(text) // 4. Subclasses with a real
        tokenizer override it for accuracy.
        """
        return len(text) // 4

    def _enforce_model_capability(self) -> None:
        """Deny the call when the bound capability bag does not grant this model.

        Concrete adapters call this at the start of invoke / ainvoke / stream /
        astream so every LLM entry point (planner, agent rewrite, summarizer,
        grading tools, direct acall) shares one seam.
        """
        enforce_model_capability_for_llm(self)

    def _refuse_images_without_vision(self, messages: List[Message]) -> None:
        """Raise when a message carries images this model cannot deliver.

        An adapter whose payload path cannot place images calls this where
        it builds provider messages, so image bytes are refused on the
        typed channel instead of silently dropped. A model whose
        capabilities declare vision never refuses here; its payload path
        carries the images instead.

        Raises:
            ConfigurationError: When a message carries images and the
                capabilities do not declare vision. The caller fixes the
                setup: a vision-capable model, or messages without images.
        """
        # Only an exact True declares vision, so a forged record's value
        # never has its own truth method run here.
        if self.get_model_capabilities().vision is True:
            return
        if any(message.images for message in messages):
            raise ConfigurationError(
                f"{type(self).__name__} received a message carrying images "
                "but does not declare the vision capability; use a "
                "vision-capable model or send messages without images."
            )

    def _checked_messages(self, messages: Sequence[Message]) -> Sequence[Message]:
        """Return messages unchanged when they keep the message-role contract, or refuse them.

        An adapter calls this where it builds provider messages, on every
        entry, before any transport call. In order: every role is one of
        fairlib's Role names; system messages form a leading run only, so a
        system message after any non-system message is refused, never moved
        or sent in place; and the tool-turn rule of the model's capabilities
        holds. A model that declares tool_results False refuses every role
        "tool" message and every assistant message carrying tool_calls; a
        model that declares it True refuses what tool_turn_violation
        reports (an unkeyed or unpaired tool turn, a malformed tool_calls
        entry). Nothing is reordered, merged or dropped. Adjacent same-role
        turns, a history ending on an assistant turn and an assistant call
        left unanswered are not refused here; the provider or the template
        refuses those, and the adapter types that refusal.

        Raises:
            ConfigurationError: Naming the adapter class, the index of the
                offending message and the rule. The caller fixes the request:
                system text mid-conversation goes in a user turn, and a tool
                result for a model without tool_results goes in a user turn.
        """
        adapter = type_name(self)
        began = False
        tool_messages_seen = False
        for index, message in enumerate(messages):
            role = message.role
            if type(role) is not str or not _is_role(role):
                raise ConfigurationError(
                    f"{adapter} refused message {index}: its role is not one of "
                    f"{', '.join(sorted(ROLE_VOCABULARY))}."
                )
            if role == "system":
                if began:
                    raise ConfigurationError(
                        f"{adapter} refused message {index}: a system message after "
                        "a non-system message; system messages form a leading run "
                        "only, so send this text as a user turn."
                    )
                continue
            began = True
            if role == "tool" or (role == "assistant" and message.tool_calls):
                tool_messages_seen = True
        if not tool_messages_seen:
            return messages
        # Only an exact True declares native tool results, so a forged
        # record's value never has its own truth method run here.
        if self.get_model_capabilities().tool_results is not True:
            for index, message in enumerate(messages):
                if message.role == "tool" or (
                    message.role == "assistant" and message.tool_calls
                ):
                    raise ConfigurationError(
                        f"{adapter} refused message {index}: the model does not "
                        "declare the tool_results capability, so it carries no role "
                        "'tool' message and no assistant tool_calls; send the "
                        "result as user text."
                    )
        violation = tool_turn_violation(messages)
        if violation is not None:
            raise ConfigurationError(f"{adapter} refused {violation}.")
        return messages

    def _checked_call_options(self, kwargs: Mapping[str, Any]) -> Dict[str, Any]:
        """Return a call's options keyed by base str names, or refuse them.

        Every call entry rebinds its keyword arguments to this result
        before reading them, so each alias, lookup, and SDK argument that
        follows sees the name the check saw, whatever the caller's key
        object says about its own equality.

        A model declares the provider-neutral generation options it
        carries in the generation_options field of its capabilities, the
        way it declares vision. An option the provider has no field for is
        refused on the typed channel here, so it is a wiring error the
        caller can fix rather than a raw error out of the SDK, a provider
        degradation for a local mistake, or a value the provider quietly
        ignores.

        Only the neutral vocabulary is policed. An explicit provider name
        a caller passes on purpose (max_output_tokens, num_predict,
        max_new_tokens) is not this helper's business and still wins.

        Raises:
            ConfigurationError: When a key is not a str, two keys read as
                the same name, or the call names a neutral generation
                option the model does not declare. The caller fixes the
                setup: drop the option, or bind a model that carries it.
        """
        options = canonical_option_names(kwargs, f"{type(self).__name__} call options")
        declared = self.get_model_capabilities().generation_options
        # A record built by the constructor declares a frozenset of neutral
        # names. Anything else is a forged record that declares nothing, so
        # every option passes as it did with no declaration; the container
        # is classified before it is iterated and each entry before it is
        # read, and only names in the neutral vocabulary count as carried,
        # which also bounds the refusal below to that vocabulary.
        if type(declared) is not frozenset:
            return options
        carried = {
            exact_str(name)
            for name in declared
            if type(name) is str and name in GENERATION_OPTION_NAMES
        }
        refused = sorted(
            name
            for name in options
            if name in GENERATION_OPTION_NAMES and name not in carried
        )
        if refused:
            raise ConfigurationError(
                f"{type(self).__name__} does not carry the generation "
                f"option(s) {', '.join(refused)}; it carries "
                f"{', '.join(sorted(carried)) or 'none'}."
            )
        return options

    def _checked_persisted_options(self, kwargs: Mapping[str, Any]) -> Dict[str, Any]:
        """Validate call options that describe_config may persist."""
        options = self._checked_call_options(kwargs)
        credential_path = _credential_option_path(options)
        if credential_path is not None:
            raise ConfigurationError(
                f"{type(self).__name__} options must not contain credential field "
                f"{credential_path!r}; configure credentials through the adapter's "
                "dedicated constructor argument."
            )
        return options

    def _check_context_window_usage(
        self, messages: List[Message], threshold: float = 0.5
    ) -> None:
        """
        Logs a warning if the messages consume a large portion of the model's
        context window.

        Args:
            messages: The messages about to be sent to the model.
            threshold: The fraction (0.0 to 1.0) of the context window at or
                above which a warning is emitted. Defaults to 0.5.
        """
        # A record built by the constructor never carries anything but None
        # or a positive int of at most 64 bits. The reader applies the
        # constructor's own rule (exactly int, then int's own bit length and
        # sign) before any comparison, so a forged record's value of another
        # type, an int subclass, or a non-positive int is an unknown window
        # that is never compared or divided by and never runs its own methods.
        max_context = self.get_model_capabilities().max_context_window
        if (
            type(max_context) is not int
            or int.bit_length(max_context) > 64
            or max_context <= 0
        ):
            return

        total_tokens = sum(
            self.estimate_token_count(msg.content or "") for msg in messages
        )

        usage_ratio = total_tokens / max_context
        if usage_ratio < threshold:
            return

        pct = usage_ratio * 100
        warning = (
            f"Context window usage is high: ~{total_tokens} tokens of "
            f"{max_context} ({pct:.1f}%)."
        )

        system_tokens = sum(
            self.estimate_token_count(msg.content or "")
            for msg in messages
            if msg.role == "system"
        )
        if system_tokens:
            sys_pct = (system_tokens / max_context) * 100
            warning += (
                f" System prompt accounts for ~{system_tokens} tokens "
                f"({sys_pct:.1f}% of context window)."
            )

        logger.warning(warning)

    _event_bus: Optional["AbstractEventBus"] = None
    _invocation_identity: Optional[ModelIdentity] = None
    _cost_budget: Optional["CostBudget"] = None

    capture_rendered_prompt: bool = False
    """Whether ModelRequestEvent.rendered carries the text the model reads.

    Off by default, and _emit_request publishes rendered as None unless this
    is exactly True: the text carries tool output and user data to every
    subscriber and into any trace export. An adapter that can render its
    prompt takes the flag as a constructor argument (settings
    models.<alias>.kwargs.capture_rendered_prompt), sets it through
    _init_capture_rendered_prompt, and reports it in describe_config through
    _capture_rendered_prompt_kwargs; that argument is the one opt-in.
    """

    def _init_capture_rendered_prompt(self, value: object) -> None:
        """Set capture_rendered_prompt from the adapter's constructor argument.

        Raises:
            ConfigurationError: When value is not a bool; the message names
                the adapter class.
        """
        if type(value) is not bool:
            raise ConfigurationError(
                f"{type(self).__name__} capture_rendered_prompt must be a bool; "
                f"got {type_name(value)}."
            )
        self.capture_rendered_prompt = value

    def _capture_rendered_prompt_kwargs(self) -> Dict[str, Any]:
        """The describe_config adapter_kwargs entry for the capture flag.

        It names the flag only when it is on, so a description of an adapter
        built without it rebuilds one without it.
        """
        if self.capture_rendered_prompt is True:
            return {"capture_rendered_prompt": True}
        return {}

    @property
    def cost_budget(self) -> Optional["CostBudget"]:
        """CostBudget bound via bind_cost_budget, or None when unbound."""
        return self._cost_budget

    def bind_event_bus(self, bus: "AbstractEventBus") -> None:
        """Bind the bus that receives this model's ModelInvocationEvent.

        The model identity the event carries is resolved here, once, from
        describe_config, so a call body never touches the adapter's own
        description and a description that cannot be read fails at wiring
        time. An adapter that adds its own bus consumers (a circuit
        breaker, for example) overrides this and calls the base
        implementation first so the accounting event keeps its bus.
        Binding replaces any bus bound before; SimpleAgent binds its own
        bus to the model at construction, so a consumer that wants the
        events of an agent's model subscribes to the agent's bus.

        Raises:
            ConfigurationError: When describe_config cannot supply a
                non-empty model_name and provider.
        """
        self._invocation_identity = resolve_model_identity(
            lambda: self.describe_config()
        )
        self._event_bus = bus

    def bind_cost_budget(self, budget: Optional["CostBudget"]) -> None:
        """Bind one CostBudget for pre-transport reserve on this model.

        ModelInvocation and consume_model_stream reserve against the exact
        messages about to be sent, then settle via consume_reservation on
        exit (or release on failure). Pass None to clear.

        One model shares one budget: two SimpleAgents on the same LLM must
        share that CostBudget (as AgentFactory / build_worker_manager already
        do). Binding a second, different budget without clearing first is
        refused so agents cannot silently steal one model's spend slot.

        Raises:
            ConfigurationError: If budget is neither None nor a CostBudget
                (including subclasses), or a different budget is already bound.
        """
        budget = require_cost_budget(budget)
        current = self._cost_budget
        if budget is not None and current is not None and current is not budget:
            raise ConfigurationError(
                "a CostBudget is already bound to this model; share that one "
                "budget across agents that share the model (as the factory "
                "does), or bind_cost_budget(None) first."
            )
        self._cost_budget = budget

    def _invocation(self, messages: List[Message]) -> ModelInvocation:
        """Return the with-block an adapter wraps around one transport call.

        Concrete adapters open it around the body of invoke and ainvoke
        (only the one that actually reaches the provider when one
        delegates to the other) and pass the reply through completed(),
        so every one-shot call emits exactly one ModelInvocationEvent on
        the bound bus. Streams keep the ModelStream events instead.
        """
        # ModelInvocation itself refuses a bus without an identity, before
        # any transport call, so an override of bind_event_bus that skipped
        # the base implementation fails loudly here.
        return ModelInvocation(
            self._event_bus,
            identity=self._invocation_identity,
            messages=messages,
            budget=self._cost_budget,
            llm=self,
        )

    def _observed(self) -> bool:
        """Whether a bound bus receives this model's events."""
        return self._event_bus is not None and self._invocation_identity is not None

    def _emit_event(self, event: FairlibEvent) -> None:
        """Deliver one event of this model to the bound bus.

        Publishing is observability, so a bus that raises is logged and
        never fails the call. With no bus bound nothing is delivered.
        """
        bus = self._event_bus
        if bus is None:
            return
        try:
            bus.emit(event)
        except Exception as exc:  # noqa: BLE001 - a bus is consumer code
            logger.warning(
                "%s was not delivered: %s: %s",
                type_name(event),
                exception_type_name(exc),
                exception_text(exc),
            )

    def _emit_request(
        self,
        messages: Sequence[Message],
        roles: Sequence[Role],
        rendered: Optional[str] = None,
    ) -> None:
        """Publish the request an adapter built as one ModelRequestEvent on the bound bus.

        Concrete adapters call it once per call they send (a one-shot call
        or a stream; a transport retry inside that call is not another
        request), after turning messages into the provider's payload and
        before the transport call, with roles as the provider receives them
        in fairlib's Role vocabulary (system, user, assistant, tool): a
        provider's own role name is mapped back, a system instruction sent
        outside the message list is one leading system, and a message folded
        into another is left out. messages are the fairlib messages of the
        call, so the event's request_digest equals the ModelInvocationEvent
        digest of the same call. rendered is the exact text a local model
        reads; it is published only when capture_rendered_prompt is True
        (otherwise the event carries None whatever is passed) and is
        bounded by limits.mal.max_rendered_prompt_chars. With no bus bound
        nothing is computed. Publishing is observability, so a failure to
        build or deliver the event is logged and never fails the call; a
        role outside the vocabulary is logged and the event is not
        published, since it would misstate the request.
        """
        bus = self._event_bus
        identity = self._invocation_identity
        if bus is None or identity is None:
            return
        try:
            model_name, provider = identity
            names = tuple(exact_str(role) for role in roles)
            vocabulary: List[Role] = []
            foreign: List[str] = []
            for name in names:
                if _is_role(name):
                    vocabulary.append(name)
                else:
                    foreign.append(name)
            if foreign:
                # The event promises fairlib's vocabulary; an adapter that
                # passes a provider's own name has a defect of its own. The
                # conformance check request_event sees no event for the call
                # and points at this warning.
                logger.warning(
                    "%s published roles outside fairlib's Role vocabulary (%s); "
                    "the ModelRequestEvent was not published",
                    type(self).__name__,
                    ", ".join(foreign),
                )
                return
            text = (
                None
                if rendered is None or self.capture_rendered_prompt is not True
                else bounded(
                    rendered, limit("limits", "mal", "max_rendered_prompt_chars")
                )
            )
            bus.emit(
                ModelRequestEvent(
                    model_name=model_name,
                    provider=provider,
                    request_digest=request_digest(messages),
                    roles=tuple(vocabulary),
                    rendered=text,
                )
            )
        except Exception as exc:  # noqa: BLE001 - a bus is consumer code
            logger.warning(
                "ModelRequestEvent was not delivered: %s: %s",
                exception_type_name(exc),
                exception_text(exc),
            )

    def chat(self, messages: List[Message], temperature: float = 0.7) -> str:
        """A simplified chat method that returns the response content as a string."""
        response_message = self.invoke(messages, temperature=temperature)
        return response_message.content
