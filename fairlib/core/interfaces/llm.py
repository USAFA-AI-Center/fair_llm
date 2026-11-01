# <NOT_REVIEWED>
"""
Abstract interfaces for language models in the Model Abstraction Layer.

AbstractChatModel covers chat models that operate on a structured list of
messages and is the interface for agentic workflows.
"""

import abc
import threading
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
    Pattern,
    Sequence,
    Tuple,
)

from fairlib.core.budget import CostBudget, require_cost_budget
from fairlib.core.errors import (
    ConfigurationError,
)
from fairlib.core.events import FairlibEvent, ModelRequestEvent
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
    response_schema_digest,
)
from fairlib.core.types import ModelCapabilities, ModelDescription

if TYPE_CHECKING:
    from fairlib.core.event_bus import AgentEventBus

from ..message import (
    Message,
    Role,
)

logger = get_logger(__name__)


# Guards the replace of a model's bound bus set; delivery reads the set
# without it, since a replace never mutates a set a reader holds.
_BUS_BINDING_LOCK = threading.Lock()


def declares_response_schema(model: "AbstractChatModel") -> bool:
    """Whether model's capability record declares the response_schema option.

    The one reading of that declaration: a record whose generation_options
    is not a frozenset declares nothing.
    """
    declared = model.get_model_capabilities().generation_options
    return type(declared) is frozenset and "response_schema" in declared


class AbstractChatModel(abc.ABC):
    """
    An abstract interface for a chat-based language model.

    This is the primary interface for building agents. It operates on a list
    of Message objects carrying conversational history and roles (system,
    user, assistant, tool). Each contract below names the conformance check
    (fairlib.conformance.check_chat_model_conformance) that proves it on an
    implementation.

    Surface and construction: the call methods, get_model_capabilities,
    describe_config and estimate_token_count are present (declared_surface);
    describe_config returns a ModelDescription with a non-empty adapter,
    model_name and provider (describe_config); the class accepts model_name,
    timeout and options by keyword, the names ModelManager builds it with
    (construction); get_model_capabilities returns a ModelCapabilities record
    (capabilities); estimate_token_count is a non-negative int that does not
    shrink as text grows (token_estimate).

    Replies: ainvoke returns one assistant Message
    (ainvoke_returns_assistant_message), and invoke agrees with it on the
    same request (sync_async_parity); stream and astream yield Message chunks that join
    to ainvoke's content (streaming_consistency); ainvoke yields to the event
    loop while it waits (ainvoke_cooperates_with_the_loop) and runs a bound
    CostBudget's reserve and settle off the event-loop thread
    (ainvoke_budget_steps_off_loop); identical calls
    send identical payloads, with no state carried between calls
    (stateless_calls). A provider failure raises a provider-tagged
    AdapterError (typically DegradedResponse), never a raw exception
    (typed_failure). A reply the provider billed that the implementation
    refuses (a refusal, a body with no text) raises a DegradedResponse
    carrying that reply's usage, so a bound CostBudget is charged for it
    once (billed_failure_accounting).

    Concurrency: one instance serves concurrent calls from several tasks,
    several threads, or both. Each call sends its own request and returns
    or raises its own outcome; each invoke or ainvoke publishes exactly one
    ModelInvocationEvent and each stream consumed through
    consume_model_stream one ModelStreamStartEvent / ModelStreamEndEvent
    pair; no call is lost or duplicated, and each takes its own budget
    step. get_model_capabilities().guaranteed_concurrent_calls is a floor:
    invoke and ainvoke each serve at least that many calls in flight at
    once (the largest count so guaranteed) before any call can wait on a
    bound of the implementation's client side (a local model's one
    generation at a time, a transport's connection pool); more may run, and
    None declares no such bound. A call that waits on a bound ends in a
    typed outcome within its timeout (concurrent_calls, which runs invoke
    and ainvoke).

    Message roles: an implementation sends the messages as given. The
    leading run of system messages is the system instruction and reaches the
    provider (system_message_delivery); every other message reaches it once,
    in order (message_order_delivery). A system message after any
    non-system message is refused with ConfigurationError naming its index,
    never moved, merged or sent in place; a role outside the Role vocabulary
    is refused the same way (non_leading_system_refusal). Only an assistant
    message carries tool_calls: tool_calls on any other role is refused the
    same way, whatever the model declares (tool_calls_role_refusal). Every
    entry checks this through _checked_messages before any transport call.

    Control tokens: message text is text. A span of a message's content,
    name or tool_call_id, or of a tool call's id, function name or any
    string of its arguments, that spells one of the model's control-token
    texts never reaches the model as that token. control_token_texts
    declares those texts: the model's control tokens and the added tokens
    its prompt formatter frames turns, tool calls or tool results with, or
    frozenset() when the provider's wire carries roles as structure and
    never as text. The default refuses, so an adapter that has not declared
    is never read as having none (control_token_texts_declared). An adapter
    that formats a templated prompt passes the messages through
    _neutral_messages, which writes an ASCII space after the first
    character of every declared text it finds, in one pass that leaves
    none; the suite forges every declared
    text into those fields and fails a request that carries one verbatim
    (control_token_text_inert). An adapter that never calls the
    helper is caught by that check only when it declares a non-empty
    vocabulary or its case states the model's real one
    (ChatModelConformanceCase.expected_control_texts); an empty declaration
    for a templated model with no expected set is the adapter author's
    word and goes unchecked.

    Tool turns: a model whose capabilities declare tool_results True carries
    a role "tool" message only when its tool_call_id equals the id of a
    tool_calls entry on the nearest preceding assistant message, and sends
    it as the provider's tool-result turn in position after that assistant
    turn rendered with its calls; a tool_calls entry is the mapping
    {"id": str, "type": "function", "function": {"name": str, "arguments":
    mapping}}, converted to the provider's wire shape by the adapter. A
    model that declares False refuses every role "tool" message and every
    assistant message carrying tool_calls. Both are checked by
    _checked_messages through tool_turn_violation (tool_result_handling).
    Adjacent same-role turns, a history ending on an assistant turn and an
    assistant call left unanswered are not refused by the check; the
    provider or the template refuses them, typed.

    Options: a call option or a constructor option is a neutral generation
    option the model declares in its capabilities, carried under the
    provider's own name where it differs, or a provider name in
    provider_option_names; every other name (a transport setting included)
    is refused with ConfigurationError, never dropped or echoed, and the
    options of a run in progress (current_generation_options) are applied
    under each call's own keywords (generation_option_handling). A stop
    list longer than the model's declared max_stop_sequences is refused the
    same way, and one of that length is carried (stop_sequence_limit). A
    call's stop adds to a stop the model was built with, both reach the
    request, and the combined list counts against that limit
    (construction_stop_merge, through _merged_option_layers). A provider
    name declared in provider_option_aliases as a synonym of a neutral
    option gets that option's checks, and a call naming both is refused the
    same way (option_synonym_handling). max_tokens, the output budget,
    reaches every request (output_budget_accepted). A message carrying
    images reaches the payload on a model that declares vision and is
    refused typed otherwise (vision_image_handling).

    A call may carry response_schema, a JSON Schema whose root type is
    object, that the reply is constrained to; it is a call-only option
    (CALL_ONLY_OPTION_NAMES), so a run's options and a model's construction
    options refuse it. A model that declares it in its capabilities carries
    it, under any declared synonym alike, and names its schema dialect by
    overriding response_schema_refusal; a schema the model cannot express,
    and any schema on a model that does not declare it, is refused with
    ConfigurationError before transport. The ModelRequestEvent of a call
    that carried one states its digest (response_schema_handling).

    Every input-side refusal (role, tool turn, the capability gate of
    _enforce_model_capability (model_capability_gating), the options of
    _checked_call_options, the images of _refuse_images_without_vision) runs
    on each of invoke, ainvoke, stream and astream, and a refused request
    reaches no transport and publishes no ModelRequestEvent. A request the
    capability gate refuses publishes one CapabilityDeniedEvent on every
    bound bus instead.

    Usage: every one-shot reply carries the provider's Usage
    (usage_reporting), and the last chunk of a stream carries it, with a
    done_reason. A stream that receives usage before its end yields it as
    it arrives, on a chunk whose content is empty and whose Usage names no
    done_reason, and only when a token count changed; the terminal provider
    chunk's usage is the final one, never a partial. Partials are
    cumulative: each carries at least one token count, a count that was an
    int stays an int and never decreases (None may come before an int), and
    the final Usage is no smaller on every count present in both. No chunk
    with content carries a Usage before the last (streaming_usage).
    consume_model_stream charges the last usage seen when the stream ends
    in a DegradedResponse that carries none, so a stream that fails after
    the provider reported usage is charged it once; a cancelled stream is
    charged nothing (billed_failure_accounting, through
    billed_stream_failure_mode).

    Events: every call an implementation sends is observable on every bound
    bus: one ModelRequestEvent (published through _emit_request, after the
    provider payload is built) carries the role sequence the provider
    receives (request_event), and one-shot calls also emit one
    ModelInvocationEvent (through _invocation) carrying the accounting
    (model_invocation_event); the two share request_digest. bind_event_bus
    adds a bus and unbind_event_bus removes one binding; each bound bus hears
    every event once (bus_fan_out). An adapter publishes through these
    helpers and overrides neither bind method.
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

    provider_option_aliases: Mapping[str, str] = MappingProxyType({})
    """The provider synonyms of neutral generation options, synonym -> neutral name.

    A provider name the adapter accepts that spells a neutral option (a
    stop_sequences that is stop, a max_output_tokens that is max_tokens) is
    declared here. Each synonym is one of provider_option_names and each
    target is a name in GENERATION_OPTION_NAMES or CALL_ONLY_OPTION_NAMES;
    the declaration is a dict
    or a read-only mapping proxy of exact str, and one that breaks this is
    refused with ConfigurationError on every option check, never read as
    none. The option rule (_checked_option_names) applies the neutral
    option's value checks to a synonym's value, and refuses a call that
    names a neutral option together with a synonym of it, or two synonyms
    of one neutral option, so an adapter maps at most one of them onto its
    wire name. The empty default declares no synonym.
    """

    def control_token_texts(self) -> frozenset[str]:
        """The texts of the model's control tokens, which message text never reaches it as.

        An adapter returns its model's control-token texts (the turn,
        tool-call and tool-result markers its prompt formatter writes, and
        the special tokens of its vocabulary), or frozenset() when the
        provider's wire carries roles as structure and never as text, as
        the hosted chat APIs do. Each text holds at least two characters
        and no whitespace character: _neutral_messages writes an ASCII
        space after its first character, which breaks no shorter text, and
        a text holding whitespace could be completed by a space it writes.
        An adapter that reads its vocabulary from its server may raise
        ConfigurationError until that read has happened; the conformance
        check sends one request and asks again.

        Raises:
            ConfigurationError: By default, naming the adapter: an adapter
                that has not declared is never read as having no control
                tokens.
        """
        raise ConfigurationError(
            f"{type_name(self)} declares no control-token texts: return the "
            "model's control-token texts, or frozenset() when the provider's wire "
            "carries roles as structure and never as text."
        )

    def _control_text_pattern(self) -> Optional[Pattern[str]]:
        """The pattern for the declared control-token texts; None for none."""
        from fairlib.core._model_gates import control_text_pattern

        cache = control_text_pattern(self, self._control_text_cache)
        self._control_text_cache = cache
        return cache[1]

    def _neutral_messages(self, messages: Sequence[Message]) -> List[Message]:
        """Return messages with every declared control-token text made inert.

        An adapter calls this where it builds a templated prompt, after
        _checked_messages. A refusal is a ConfigurationError.
        """
        from fairlib.core._model_gates import neutral_messages

        return neutral_messages(self, self._control_text_pattern(), messages)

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
        astream. A denial is published as one CapabilityDeniedEvent on every
        bus bound to this model and then raised.
        """
        from fairlib.core._model_gates import enforce_model_capability

        enforce_model_capability(self, self._bound_buses, self._emit_event)

    def _refuse_images_without_vision(self, messages: List[Message]) -> None:
        """Raise ConfigurationError when a message carries media this model cannot deliver.

        An adapter calls this where it builds provider messages.
        """
        from fairlib.core._model_gates import refuse_images_without_vision

        refuse_images_without_vision(self, messages)

    def _checked_messages(self, messages: Sequence[Message]) -> Sequence[Message]:
        """Return messages unchanged when they keep the message-role contract, or refuse them.

        An adapter calls this where it builds provider messages, on every
        entry, before any transport call. A refusal is a ConfigurationError.
        """
        from fairlib.core._model_gates import checked_messages

        return checked_messages(self, messages)

    def _checked_call_options(self, kwargs: Mapping[str, Any]) -> Dict[str, Any]:
        """Return a call's options, run options applied, keyed by base str names, or refuse them.

        Every call entry rebinds its keyword arguments to this result before
        reading them. A refusal is a ConfigurationError.
        """
        from fairlib.core._model_gates import checked_call_options

        return checked_call_options(self, kwargs)

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        """Why this model cannot constrain its reply to schema, or None when it can.

        A planner asks before it sends a schema, and every call entry asks
        again through _checked_call_options, so a schema the model cannot
        express is refused with ConfigurationError before any transport
        call, never sent for the provider to reject or to ignore in part.
        The reason names the JSON Schema keyword and where it sits, never a
        value. A model that declares response_schema in its capabilities
        overrides this with its own schema dialect: the keywords its
        provider enforces are sent, a value constraint the provider cannot
        enforce but validation still judges (a numeric or length bound,
        maxItems, a pattern) is left out of what is sent, and anything else
        is refused. The default refuses: a model that does not declare
        response_schema answers that it does not, and one that declares it
        without overriding this method answers that it names no schema
        dialect (conformance check response_schema_handling).

        Args:
            schema: The JSON Schema a call would carry as response_schema.

        Returns:
            None when the model carries schema; otherwise the reason it
            cannot.
        """
        adapter = type_name(self)
        if not declares_response_schema(self):
            return f"{adapter} does not declare response_schema"
        return (
            f"{adapter} declares response_schema but names no schema dialect; "
            "a model that declares it overrides response_schema_refusal"
        )

    def _call_response_schema(
        self, options: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Pop the call's response_schema from options, under any spelling, and return it.

        The adapter maps it onto its provider's request field, and passes it to
        _emit_request. None when the call carries none.
        """
        from fairlib.core._model_gates import call_response_schema

        return call_response_schema(self, options)

    def _merged_option_layers(
        self, *layers: Mapping[str, Any], stop_name: str = "stop"
    ) -> Dict[str, Any]:
        """Merge option layers given earliest first; stop sequences add up.

        A later layer's value wins per name, except the stop entry (named
        stop_name, the spelling the adapter carries each layer under).
        """
        from fairlib.core._model_gates import merged_option_layers

        return merged_option_layers(self, *layers, stop_name=stop_name)

    def _checked_persisted_options(self, kwargs: Mapping[str, Any]) -> Dict[str, Any]:
        """Validate constructor options that describe_config may persist.

        A refusal is a ConfigurationError.
        """
        from fairlib.core._model_gates import checked_persisted_options

        return checked_persisted_options(self, kwargs)

    def _checked_option_names(self, options: Dict[str, Any]) -> Dict[str, Any]:
        """Return options whose names the model carries, or refuse them with ConfigurationError."""
        from fairlib.core._model_gates import checked_option_names

        return checked_option_names(self, options)

    def _check_context_window_usage(
        self, messages: List[Message], threshold: float = 0.5
    ) -> None:
        """Log a warning when the messages take threshold or more of the context window."""
        from fairlib.core._model_gates import check_context_window_usage

        check_context_window_usage(self, messages, threshold)

    # id(bus) -> (bus, bind count). The bus is held, so its id cannot be
    # reused while it is bound; built at the first bind.
    _bound_buses: Optional[Dict[int, Tuple["AgentEventBus", int]]] = None
    _invocation_identity: Optional[ModelIdentity] = None
    _cost_budget: Optional["CostBudget"] = None
    # The last control-token declaration read, and the pattern built from it.
    _control_text_cache: Optional[Tuple[frozenset, Optional[Pattern[str]]]] = None

    capture_rendered_prompt: bool = False
    """Whether ModelRequestEvent.rendered carries the text the model reads.

    Off by default, and _emit_request publishes rendered as None unless this
    is exactly True: the text carries tool output and user data to every
    subscriber and into any trace export. ChatModel, or an implementation of
    this class that can render its prompt, takes the flag as a constructor
    argument (settings models.<alias>.kwargs.capture_rendered_prompt), sets it
    through _init_capture_rendered_prompt, and reports it in describe_config
    through _capture_rendered_prompt_kwargs; that argument is the one opt-in. On a
    model shared by concurrently running agents, the rendered prompt of
    every call reaches every bound bus, so each agent's subscribers read the
    others' prompts too.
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

    def bind_event_bus(self, bus: "AgentEventBus") -> None:
        """Add a bus that receives this model's events.

        A model delivers each of its events (ModelRequestEvent,
        ModelInvocationEvent, the stream events, a circuit breaker's state
        changes) once to every bound bus, in bind order. Binding adds, never
        replaces: a bus bound twice is delivered to once and stays bound
        until it is unbound twice. Whoever binds a bus unbinds it with
        unbind_event_bus; SimpleAgent binds its bus for the duration of each
        run, so a consumer that wants the events of an agent's model
        subscribes to the agent's bus, and a model call made outside a run
        reaches a bus only if the caller bound it. An adapter publishes
        through the base class and overrides neither method (conformance
        check bus_fan_out).

        The model identity the events carry is resolved here from
        describe_config, so a call body never touches the adapter's own
        description and a description that cannot be read fails at wiring
        time.

        Binding and unbinding are safe from several threads: each replaces
        the bound set under one lock, and delivery reads a snapshot.

        Raises:
            ConfigurationError: When describe_config cannot supply a
                non-empty model_name and provider, or bus has no callable
                emit.
        """
        if not callable(getattr(bus, "emit", None)):
            raise ConfigurationError(
                f"{type_name(self)}: a bound event bus needs a callable emit; "
                f"got {type_name(bus)}."
            )
        self._invocation_identity = resolve_model_identity(
            lambda: self.describe_config()
        )
        with _BUS_BINDING_LOCK:
            buses = dict(self._bound_buses or {})
            held = buses.get(id(bus))
            buses[id(bus)] = (bus, held[1] + 1 if held is not None else 1)
            self._bound_buses = buses

    def unbind_event_bus(self, bus: "AgentEventBus") -> None:
        """Remove one binding of a bus; unbinding a bus never bound does nothing.

        A bus bound twice stays bound after one unbind. Unbinding the last
        bus leaves the resolved identity in place: it is the adapter's static
        configuration.
        """
        with _BUS_BINDING_LOCK:
            buses = dict(self._bound_buses or {})
            held = buses.get(id(bus))
            if held is None or held[0] is not bus:
                return
            if held[1] > 1:
                buses[id(bus)] = (bus, held[1] - 1)
            else:
                del buses[id(bus)]
            self._bound_buses = buses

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

        Concrete adapters open it around the body of invoke (with) and
        ainvoke (async with, so a bound CostBudget's day-ledger work runs on
        the ledger's own thread, never on the event loop; the conformance
        check ainvoke_budget_steps_off_loop pins it, and a ledger write on
        an event-loop thread logs a warning) - only the one that actually
        reaches the provider when one delegates to the other - and pass the
        reply through completed(), so every one-shot call emits exactly one
        ModelInvocationEvent on the bound bus. Streams keep the ModelStream
        events instead.
        """
        # ModelInvocation itself refuses an emit target without an identity,
        # before any transport call.
        return ModelInvocation(
            self._emit_event if self._observed() else None,
            identity=self._invocation_identity,
            messages=messages,
            budget=self._cost_budget,
            llm=self,
        )

    def _observed(self) -> bool:
        """Whether at least one bound bus receives this model's events."""
        return bool(self._bound_buses) and self._invocation_identity is not None

    def _emit_event(self, event: FairlibEvent) -> None:
        """Deliver one event of this model to every bound bus, in bind order.

        Publishing is observability, so a bus that raises is logged and
        never fails the call or keeps the event from the other buses. With no
        bus bound nothing is delivered.
        """
        for bus, _count in list((self._bound_buses or {}).values()):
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
        response_schema: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Publish the request an adapter built as one ModelRequestEvent on every bound bus.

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
        reads, or on ChatModel the text of a prepared payload; it is published
        only when capture_rendered_prompt is True
        (otherwise the event carries None whatever is passed) and is
        bounded by limits.mal.max_rendered_prompt_chars. response_schema is
        the schema the call carries (_call_response_schema), as the caller
        passed it; the event carries its digest, never the schema, and None
        when the call carries none. With no bus bound
        nothing is computed. Publishing is observability, so a failure to
        build or deliver the event is logged and never fails the call; a
        role outside the vocabulary is logged and the event is not
        published, since it would misstate the request.
        """
        from fairlib.core._model_gates import _is_role

        identity = self._invocation_identity
        if not self._observed() or identity is None:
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
            self._emit_event(
                ModelRequestEvent(
                    model_name=model_name,
                    provider=provider,
                    request_digest=request_digest(messages),
                    roles=tuple(vocabulary),
                    rendered=text,
                    response_schema_digest=(
                        None
                        if response_schema is None
                        else response_schema_digest(response_schema)
                    ),
                )
            )
        except Exception as exc:  # noqa: BLE001 - a bus is consumer code
            logger.warning(
                "ModelRequestEvent was not delivered: %s: %s",
                exception_type_name(exc),
                exception_text(exc),
            )
