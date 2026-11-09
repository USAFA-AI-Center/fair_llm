# <NOT_REVIEWED>
"""ChatModel, the concrete owner that drives one AbstractModelAdapter.

An adapter states a provider's payload and makes its one transport call.
ChatModel does the rest: it gates and settles the request, publishes the request
event, joins the deltas, refuses a stream that breaks the contract, types a raw
failure, closes the adapter's iterator, and holds the call's deadline, breaker and
resends, so an adapter needs no helper and no ordering rule.
"""

import asyncio
import dataclasses
import json
import threading
from contextlib import aclosing
from typing import (
    Any,
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Pattern,
    Tuple,
    TypeVar,
    Union,
    cast,
)

from fairlib.core._control_texts import (
    control_text_pattern,
    declared_control_texts,
    neutral_messages,
)
from fairlib.core._model_gates import (
    check_context_window_usage,
    checked_messages,
    declared_capabilities,
    enforce_model_capability,
    refuse_undeclared_media,
)
from fairlib.core._option_values import checked_option_shape
from fairlib.core._resilience import GuardedCall, Resilience, checked_guard
from fairlib.core.budget import current_cost_budget
from fairlib.core.errors import (
    AdapterError,
    ConfigurationError,
    DegradedResponse,
    FairlibError,
)
from fairlib.core.event_bus import AgentEventBus, current_run_bus
from fairlib.core.events import FairlibEvent, ModelRequestEvent, ModelRetryEvent
from fairlib.core.generation_options import canonical_option_names
from fairlib.core.interfaces.model_adapter import AbstractModelAdapter
from fairlib.core.json_utils import plain_data
from fairlib.core.limits import (
    bounded,
    checked,
    exact_isinstance,
    exception_text,
    exception_type_name,
    limit,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.message import (
    Block,
    Message,
    Role,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    Usage,
)
from fairlib.core.model_events import (
    ModelFinished,
    ModelRequest,
    PreparedRequest,
    RenderedPrompt,
    TextDelta,
    ThinkingDelta,
    ToolCallDelta,
    UsageDelta,
)
from fairlib.core.model_invocation import (
    DIGEST_UNAVAILABLE,
    ModelIdentity,
    ModelInvocation,
    _carry_usage,
    request_digest,
    resolve_model_identity,
    response_schema_digest,
)
from fairlib.core.model_options import (
    call_response_schema,
    checked_call_options,
    checked_persisted_options,
    merged_option_layers,
    options_under_neutral_names,
)
from fairlib.core.tool_declarations import checked_egress_pairs
from fairlib.core.types import ModelCapabilities, ModelDescription

logger = get_logger(__name__)

_Read = TypeVar("_Read")
_Delta = Union[TextDelta, ThinkingDelta, ToolCallDelta, UsageDelta]
_EVENT_TYPES = (TextDelta, ThinkingDelta, ToolCallDelta, UsageDelta, ModelFinished)
# Guards the replace of a model's bound bus set; delivery reads the set without it,
# since a replace never mutates a set a reader holds.
_BUS_BINDING_LOCK = threading.Lock()


def _payload_text(payload: object) -> Optional[str]:
    """The payload as JSON text, a value JSON cannot hold shown as its type name.

    None when it cannot be written (a cycle, a key JSON cannot hold, a container
    whose own methods raise): capture is observability and never fails the call.
    """
    try:
        return json.dumps(payload, default=type_name, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 - the payload is adapter data
        logger.warning(
            "the prepared payload could not be captured: %s: %s",
            exception_type_name(exc),
            exception_text(exc),
        )
        return None


class _Joined:
    """The deltas of one call, and the reply its finish makes of them."""

    reply: Message

    def __init__(self) -> None:
        self.start_over()

    def start_over(self) -> None:
        """Forget every delta: the attempt that gave them failed and goes out again."""
        self._text: List[str] = []
        self._thinking: List[str] = []
        self._calls: Dict[str, Tuple[List[str], List[str]]] = {}
        self.usage: Optional[Usage] = None

    def add(self, delta: _Delta) -> None:
        """Keep one delta."""
        if exact_isinstance(delta, TextDelta):
            self._text.append(delta.text)
        elif exact_isinstance(delta, ThinkingDelta):
            self._thinking.append(delta.text)
        elif exact_isinstance(delta, ToolCallDelta):
            names, fragments = self._calls.setdefault(delta.call_id, ([], []))
            if delta.name is not None:
                names.append(delta.name)
            fragments.append(delta.arguments_json_fragment)
        elif exact_isinstance(delta, UsageDelta):
            self.usage = delta.usage

    def finish(
        self, finished: ModelFinished, refusal: Callable[..., AdapterError]
    ) -> None:
        """Make the reply: the finish's message, filled from the deltas it does not hold.

        Its usage is the finish's, else the message's own, else the last
        UsageDelta, which holds the provider's running total.
        """
        reply = finished.message
        if any(self._text) and not reply.text:
            reply = reply.with_text("".join(self._text))
        if any(self._thinking) and not _holds(reply, ThinkingBlock):
            content = (ThinkingBlock("".join(self._thinking)), *reply.content)
            reply = dataclasses.replace(reply, content=content)
        if self._calls and not _holds(reply, ToolCallBlock):
            content = (*reply.content, *self._joined_calls(refusal))
            reply = dataclasses.replace(reply, content=content)
        if finished.usage is not None:
            reply = dataclasses.replace(reply, usage=finished.usage)
        elif reply.usage is None and self.usage is not None:
            reply = dataclasses.replace(reply, usage=self.usage)
        self.reply = reply

    def _joined_calls(
        self, refusal: Callable[..., AdapterError]
    ) -> List[ToolCallBlock]:
        calls = []
        for call_id, (names, fragments) in self._calls.items():
            if not names:
                raise refusal(f"tool call {call_id!r} states no name.")
            text = "".join(fragments)
            try:
                arguments = json.loads(text) if text else {}
            except ValueError as exc:
                raise refusal(
                    f"the arguments of tool call {call_id!r} are not JSON: "
                    f"{exception_text(exc)}",
                    raw_output=text,
                ) from exc
            if type(arguments) is not dict:
                raise refusal(
                    f"the arguments of tool call {call_id!r} are not a JSON object.",
                    raw_output=text,
                )
            calls.append(ToolCallBlock(call_id, names[-1], arguments))
        return calls

    def closing_chunk(self) -> Optional[Message]:
        """The last chunk of a stream: what no delta chunk delivered, with the usage.

        Text and thinking delivered as deltas are not repeated, and tool calls
        come only here, since a fragment is no Message. None when nothing is left.
        """

        def undelivered(block: Block) -> bool:
            if exact_isinstance(block, TextBlock):
                return bool(block.text) and not any(self._text)
            if exact_isinstance(block, ThinkingBlock):
                return not any(self._thinking)
            return True

        blocks = tuple(block for block in self.reply.content if undelivered(block))
        if not blocks and self.reply.usage is None:
            return None
        return dataclasses.replace(self.reply, content=blocks)


def _holds(message: Message, kind: type) -> bool:
    return any(exact_isinstance(block, kind) for block in message.content)


def _chunk(delta: _Delta) -> Optional[Message]:
    """The Message a stream's caller gets for delta, None when it gets none."""
    if exact_isinstance(delta, TextDelta) and delta.text:
        return Message.assistant(delta.text)
    if exact_isinstance(delta, ThinkingDelta) and delta.text:
        return Message(role="assistant", content=(ThinkingBlock(delta.text),))
    if exact_isinstance(delta, UsageDelta):
        return Message.assistant("", usage=delta.usage)
    return None


def checked_construction(
    owner: str,
    options: object,
    capture_rendered_prompt: object,
    timeout: object,
    max_retries: object,
) -> Tuple[Dict[str, Any], Optional[float]]:
    """Refuse what a ChatModel refuses without reading its adapter.

    Returns the options as a plain dict and the deadline in seconds. owner names what
    is being built, for the refusal. ChatModel runs this first, and ModelManager runs
    it before a factory, so a bad row is refused with nothing built.

    Raises:
        ConfigurationError: When capture_rendered_prompt is not a bool, options is
            not a mapping or holds a call-only option or a credential, or timeout or
            max_retries is not what Resilience takes.
    """
    if type(capture_rendered_prompt) is not bool:
        raise ConfigurationError(
            f"{owner} capture_rendered_prompt must be a bool; "
            f"got {type_name(capture_rendered_prompt)}."
        )
    checked = checked_option_shape(owner, options)
    return checked, checked_guard(timeout, max_retries)


def checked_chat_model(value: object, owner: str) -> "ChatModel":
    """Return value when it is a ChatModel; a caller that takes a model runs this first.

    Raises:
        ConfigurationError: When it is not, naming owner and the type got, and saying
            to wrap an AbstractModelAdapter.
    """
    wrap = (
        " It is an AbstractModelAdapter: wrap it, as ChatModel(adapter)."
        if exact_isinstance(value, AbstractModelAdapter)
        else ""
    )
    return checked(value, ChatModel, owner, wrap)


class ChatModel:
    """Drives one AbstractModelAdapter, so implementing only its members gives a full model.

    Pass an adapter: ChatModel(MyAdapter()). One instance serves concurrent calls.
    A call is async: await ainvoke, or iterate astream with async for, and a sync
    caller writes asyncio.run(model.ainvoke(messages)).
    Each call runs the gates, builds a ModelRequest, asks the adapter's prepare for
    the payload, iterates its generate, and returns the Message of its
    ModelFinished, filled from the deltas it does not hold. A stream yields a
    Message per text or thinking delta, one with no content per UsageDelta, and a
    last chunk with the usage and any tool calls.

    Every call first awaits the adapter's settle, so the gates read what it settled.
    A raw failure of it becomes a provider-tagged DegradedResponse of its kind. A
    failed settle publishes one failed ModelInvocationEvent with the digest
    DIGEST_UNAVAILABLE and a message count of 0, publishes no ModelRequestEvent, and
    runs no budget accounting, so a budget out of room does not hide the failure. On
    astream it raises at the first chunk.

    The gates run on every entry before prepare, in this order: the context-window
    warning, the capability gate, the option rule over the run's and the call's
    options and the adapter's declared provider names and synonyms, the response
    schema's value and dialect, the merge with the construction options, the
    message roles and tool turns, the media the capabilities declare, and the
    control-token neutralizing. A refused request reaches no transport and publishes
    no ModelRequestEvent or ModelInvocationEvent, and one the capability gate refuses
    publishes one CapabilityDeniedEvent on each bus of the call. On either entry it
    reserves no budget, so a request both over budget and refused is refused for the
    request. A refusal is a ConfigurationError or CapabilityDeniedError, and a raw failure
    of an adapter's declaration while the gates read it is a ConfigurationError.

    options holds what the model was built with. It is checked once, here, by the
    same option rule, which also refuses a credential and a per-call option, and
    each call merges it with its own. Its names go to describe_config.

    capture_rendered_prompt, off by default, makes ModelRequestEvent.rendered carry
    the text the adapter renders, or else its prepared payload as JSON text, so
    capture works on every adapter, remote included. ModelRequest.capture is True only
    when the call has a bus, since with none nobody reads the text and an adapter that
    renders would send a request for nothing.

    An adapter has no bus: a FairlibEvent its generate yields is published on each
    bus of the call and reaches no caller.

    A raw exception out of generate becomes a provider-tagged DegradedResponse and
    one out of prepare a provider-tagged AdapterError; a FairlibError passes as
    raised and a cancellation passes through. A stream with no ModelFinished, a
    value after the finish, a RenderedPrompt out of place, or anything that is no
    event is refused with AdapterError. The adapter's iterator is closed on every
    path.

    A call's buses are every bus bound to this model and the bus of the agent run it
    is made in, each once, so agents sharing one model each hear their own calls. Every
    call is observable on each of its buses. It publishes one ModelRequestEvent,
    holding the roles the provider receives, and one ModelInvocationEvent with its
    accounting, on ainvoke and astream alike; the two share request_digest. A stream
    a chunk reached states on it what it was charged, however it ended. A reply the
    provider billed and the adapter refused is charged the usage its
    DegradedResponse carries.
    One instance serves concurrent calls from several tasks, several threads, or
    both; each sends its own request, ends in its own outcome and takes its own budget
    step.

    timeout is the deadline in seconds, off by default. On ainvoke it bounds the whole
    call, the read of settle, every attempt and every wait included. On astream it
    bounds the wait for each chunk and each attempt. Its expiry is a provider-tagged
    DegradedResponse of kind TIMEOUT, and it is final.

    max_retries is how many times one call is resent, off by default. A DegradedResponse
    is resent when it is retryable, no delta has reached a stream's caller, neither it
    nor a UsageDelta before it states usage, since a provider that counted may have
    billed, resends remain, and the wait fits the time left: its retry_after when it
    states one, else settings.llm.retry_backoff_seconds doubling per resend. A wait that
    does not fit ends the call with that failure. A failed settle is resent under the
    same rule, and from the same count. A DegradedResponse that ends a call with no usage
    of its own carries the last UsageDelta, so the call is charged it. A retry_after is
    waited no longer than limits.mal.max_retry_after_seconds when that is set. One call
    publishes one ModelRequestEvent, runs prepare once, is charged once and
    publishes one ModelInvocationEvent, whatever the attempts; each resend publishes
    ModelRetryEvent before its wait.

    The breaker reads settings.breaker when the model is built, counts each attempt, and
    publishes BreakerStateChangeEvent on each bus of the call. An open one refuses a
    call with CIRCUIT_OPEN, which is not resent. Until settle has once succeeded it runs
    under the breaker too, so a read that succeeds may close a half-open breaker; after
    that it proves nothing of the provider, so the transport call is the probe.

    A call is charged to the CostBudget in force where it is made (cost_budget_scope,
    which an agent's run opens), read once after the gates. The model holds no budget,
    so agents sharing it hold budgets of their own. It reserves the call's estimate,
    charges the reply's usage, and on a failure charges the usage its DegradedResponse
    carries or else hands the reservation back. A stream that delivered a chunk to its
    caller is charged however it ends: the usage its failure carries, else the last its
    chunks carried, else the whole reservation. network_egress states the adapter's
    transport targets.

    Raises:
        ConfigurationError: When adapter is not an AbstractModelAdapter,
            capture_rendered_prompt is not a bool, options breaks the option rule,
            timeout is not a positive number of seconds or None, or max_retries is not
            a non-negative int.
    """

    def __init__(
        self,
        adapter: AbstractModelAdapter,
        *,
        options: Optional[Mapping[str, Any]] = None,
        capture_rendered_prompt: bool = False,
        timeout: Optional[float] = None,
        max_retries: int = 0,
    ) -> None:
        checked(adapter, AbstractModelAdapter, "ChatModel")
        self._adapter = adapter
        options, seconds = checked_construction(
            type_name(adapter), options, capture_rendered_prompt, timeout, max_retries
        )
        self.capture_rendered_prompt = capture_rendered_prompt
        # id(bus) -> (bus, bind count). The bus is held, so its id cannot be reused
        # while it is bound.
        self._bound_buses: Dict[int, Tuple[AgentEventBus, int]] = {}
        self._invocation_identity: Optional[ModelIdentity] = None
        self._control_texts: Optional[Tuple[frozenset, Optional[Pattern[str]]]] = None
        self._options = self._gated(
            lambda: plain_data(
                options_under_neutral_names(
                    adapter, checked_persisted_options(adapter, options)
                )
            )
        )
        self._settle_read = False
        self._guard = Resilience(
            self._provider() or type_name(adapter),
            seconds,
            emit=self._emit_event,
            max_retries=max_retries,
        )

    def get_model_capabilities(self) -> ModelCapabilities:
        """The adapter's record, so a caller reads its fields and checks none of them.

        Raises:
            ConfigurationError: When it is not a ModelCapabilities.
        """
        return declared_capabilities(self._adapter)

    def describe_config(self) -> ModelDescription:
        """The adapter's description, with what this model was built with among its kwargs.

        It names the capture flag, the options, the deadline and the resends only when
        they are set, so a description of a model built without them rebuilds one without.
        """
        described = self._adapter.describe_config()
        held: Dict[str, Any] = {}
        if self.capture_rendered_prompt:
            held["capture_rendered_prompt"] = True
        if self._options:
            held["options"] = plain_data(self._options)
        if self._guard.timeout is not None:
            held["timeout"] = self._guard.timeout
        if self._guard.max_retries:
            held["max_retries"] = self._guard.max_retries
        if not held:
            return described
        return dataclasses.replace(
            described, adapter_kwargs={**described.adapter_kwargs, **held}
        )

    def network_egress(self) -> Tuple[Tuple[str, int], ...]:
        """The (host, port) pairs the adapter says its transport call contacts.

        Raises:
            ConfigurationError: When the answer is not a sequence of (host: str,
                port: int in 0..65535) pairs with no blank host, or the adapter's
                declaration fails with a raw exception. A FairlibError it raises
                passes as raised.
        """
        return self._gated(
            lambda: checked_egress_pairs(
                self._adapter.network_egress(),
                where=f"{type_name(self._adapter)}.network_egress()",
            ),
            "state its network egress",
        )

    def estimate_token_count(self, text: str) -> int:
        """The adapter's estimate of how many tokens text takes."""
        return self._adapter.estimate_token_count(text)

    def control_token_texts(self) -> frozenset[str]:
        """The adapter's control-token texts, which message text never reaches it as.

        Raises:
            ConfigurationError: When the adapter has not declared them, naming its
                class, or its declaration fails with a raw exception. A FairlibError
                of another type passes as raised.
        """
        return self._gated(
            lambda: declared_control_texts(self._adapter),
            "state its control-token texts",
        )

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        """Why the adapter cannot constrain a reply to schema, or None when it can.

        A planner asks before it sends a schema, and every call that carries one is
        refused with this reason before any transport call.
        """
        return self._adapter.response_schema_refusal(schema)

    def bind_event_bus(self, events: AgentEventBus) -> None:
        """Add a bus that hears every call of this model, wherever it is made.

        A call publishes its events once on each bus bound here, in bind order, and
        then on the bus of the agent run it is made in, so a consumer of one agent's
        calls subscribes to that agent's bus and binds nothing. Binding adds, never
        replaces: a bus bound twice is delivered to once and stays bound until it is
        unbound twice. Whoever binds a bus unbinds it. Binding and unbinding are safe
        from several threads. None is refused: a bus leaves with unbind_event_bus.

        The identity the events carry is resolved here from describe_config, so a
        description that cannot be read fails at wiring time; a call in a run
        resolves it the same way when nothing bound it first.

        Raises:
            ConfigurationError: When describe_config cannot supply a non-empty
                model_name and provider, or events is not an AgentEventBus.
        """
        checked(events, AgentEventBus, "ChatModel.bind_event_bus")
        self._invocation_identity = resolve_model_identity(self.describe_config)
        with _BUS_BINDING_LOCK:
            buses = dict(self._bound_buses)
            held = buses.get(id(events))
            buses[id(events)] = (events, held[1] + 1 if held is not None else 1)
            self._bound_buses = buses

    def unbind_event_bus(self, events: AgentEventBus) -> None:
        """Remove one binding of events; unbinding a bus never bound does nothing.

        A bus bound twice stays bound after one unbind. Unbinding the last bus leaves
        the resolved identity in place: it is the adapter's static configuration.
        """
        with _BUS_BINDING_LOCK:
            buses = dict(self._bound_buses)
            held = buses.get(id(events))
            if held is None or held[0] is not events:
                return
            if held[1] > 1:
                buses[id(events)] = (events, held[1] - 1)
            else:
                del buses[id(events)]
            self._bound_buses = buses

    def _buses(self) -> Tuple[AgentEventBus, ...]:
        """The buses a call made here publishes on: the bound ones, then the run's.

        Raises:
            ConfigurationError: When a bus is there and describe_config cannot
                supply the identity its events carry.
        """
        buses = tuple(bus for bus, _count in self._bound_buses.values())
        run = current_run_bus()
        if run is not None and all(bus is not run for bus in buses):
            buses += (run,)
        if buses and self._invocation_identity is None:
            self._invocation_identity = resolve_model_identity(self.describe_config)
        return buses

    def _observed(self) -> bool:
        """Whether at least one bus receives this call's events."""
        return bool(self._buses())

    def _emit_event(self, event: FairlibEvent) -> None:
        """Deliver one event to each bus of the call once, in the order _buses gives.

        Publishing is observability, so a bus that raises is logged and never fails the
        call or keeps the event from the other buses.
        """
        for bus in self._buses():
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
        self, request: ModelRequest, roles: Tuple[Role, ...], rendered: Optional[str]
    ) -> None:
        """Publish one call's request as one ModelRequestEvent on each bus of the call.

        roles are what the prepared request states, and rendered is bounded by
        limits.mal.max_rendered_prompt_chars. A failure to build or deliver the event
        is logged and never fails the call.
        """
        identity = self._invocation_identity
        if not self._observed() or identity is None:
            return
        schema = request.response_schema
        try:
            self._emit_event(
                ModelRequestEvent(
                    model_name=identity[0],
                    provider=identity[1],
                    request_digest=request.request_digest,
                    roles=roles,
                    rendered=(
                        None
                        if rendered is None
                        else bounded(
                            rendered,
                            limit("limits", "mal", "max_rendered_prompt_chars"),
                        )
                    ),
                    response_schema_digest=(
                        None if schema is None else response_schema_digest(schema)
                    ),
                )
            )
        except Exception as exc:  # noqa: BLE001 - a bus is consumer code
            logger.warning(
                "ModelRequestEvent was not delivered: %s: %s",
                exception_type_name(exc),
                exception_text(exc),
            )

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """Return the assistant's whole reply as one Message.

        Options are neutral generation options the adapter declares, or names in its
        provider_option_names. max_tokens is the output budget, under that one name
        whatever the provider calls it, and the agent's length-retry policy rests on
        it. A tools keyword holds the ToolSpec entries of ModelRequest.tools, and is
        refused on a model that does not declare tool_calling.

        Raises:
            ConfigurationError: When a gate refuses the request.
            DegradedResponse: When the provider call fails, carrying its kind and
                recovery fields, so a caller reacts to typed fields and never to prose.
        """
        call = self._guard.call(per_wait=False)
        try:
            await self._adapter_settled(call)
        except FairlibError as failure:
            # No request was built and messages has passed no gate, so the block
            # is given none of them to read. Nothing was sent, so no budget is held
            # and the failure comes out whatever the budget says. The block opens
            # after the read, so it is told when the read began.
            async with ModelInvocation(
                self._emit_event if self._observed() else None,
                identity=self._invocation_identity,
                messages=[],
                measured=(DIGEST_UNAVAILABLE, 0),
                started=call.started,
            ):
                raise failure
        request = self._request(messages, kwargs)
        async with ModelInvocation(
            self._emit_event if self._observed() else None,
            identity=self._invocation_identity,
            messages=messages,
            budget=current_cost_budget(),
            llm=self,
            measured=(request.request_digest, len(request.messages)),
        ) as invocation:
            joined = _Joined()
            async with aclosing(
                self._chunks(request, joined, call, stream=False)
            ) as chunks:
                async for _ in chunks:
                    pass
            return invocation.completed(joined.reply)

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncGenerator[Message, None]:
        """Yield the reply as Message chunks, iterated with async for and never awaited.

        Chunks hold reply content only, and a failure raises rather than appearing as a
        chunk, so a consumer that renders a stream wraps its iteration. Options are
        those of ainvoke. Since this is an async generator, a failure raises at the
        first chunk, not at this call.

        Once a chunk has reached the caller the stream is charged however it ends, by
        a close, a break, a cancel, a timeout or any other failure: the usage its
        failure carries, else the last usage its chunks carried, else its whole
        reservation. Under a budget a DegradedResponse then says so on its usage, a
        Usage with no token count standing for the reservation. One ended before any
        chunk reached the caller hands its reservation back. Nothing reads the
        provider's stream on after a close. On an observed model the stream
        publishes one ModelInvocationEvent as it ends, as ainvoke does, whose usage
        is that charge.

        Raises:
            ConfigurationError: When a gate refuses the request.
            BudgetExceededError: When the CostBudget in force has no room for it.
            DegradedResponse: When the provider call fails, before or during iteration.
        """
        call = self._guard.call(per_wait=True)
        try:
            await self._adapter_settled(call)
        except FairlibError as failure:
            # As on ainvoke: no request was built, nothing was sent and no
            # budget is held, so the block reads no message.
            async with ModelInvocation(
                self._emit_event if self._observed() else None,
                identity=self._invocation_identity,
                messages=[],
                measured=(DIGEST_UNAVAILABLE, 0),
                started=call.started,
            ):
                raise failure
        request = self._request(messages, kwargs)
        async with ModelInvocation(
            self._emit_event if self._observed() else None,
            identity=self._invocation_identity,
            messages=messages,
            budget=current_cost_budget(),
            llm=self,
            measured=(request.request_digest, len(request.messages)),
        ) as invocation:
            joined = _Joined()
            async with aclosing(
                self._chunks(request, joined, call, stream=True)
            ) as chunks:
                async for chunk in chunks:
                    invocation.delivering(chunk)
                    yield chunk
            closing = joined.closing_chunk()
            if closing is not None:
                invocation.delivering(closing)
                yield closing
            invocation.completed(joined.reply)

    async def _adapter_settled(self, call: GuardedCall) -> None:
        """Await the adapter's settle under the guard, resending by the retry rule."""
        while True:
            try:
                await self._guard.invoke_async(
                    self._adapter_settle,
                    operation="the model call, before its request was sent, "
                    "while the adapter read what the model declares",
                    call=call,
                    counted=not self._settle_read,
                )
            except DegradedResponse as failure:
                if not await self._waited_to_resend(failure, call):
                    raise
            else:
                self._settle_read = True
                return

    async def _adapter_settle(self) -> None:
        """One read of settle; a raw failure is I/O, so it is classified."""
        try:
            await self._adapter.settle()
        except Exception as exc:  # noqa: BLE001 - adapter code is not trusted to be typed
            if exact_isinstance(exc, FairlibError):
                raise
            raise DegradedResponse.classify(exc, provider=self._provider()) from exc

    async def _waited_to_resend(
        self, failure: DegradedResponse, call: GuardedCall
    ) -> bool:
        """Whether failure's call goes out again, having published and waited if so.

        A breaker this failure opened refuses the next attempt at once, so that attempt
        goes with no wait and no event: nothing is resent.
        """
        wait = self._guard.resend_wait(failure, call)
        if wait is None:
            return False
        if self._guard.circuit_open():
            return True
        identity = self._invocation_identity if self._observed() else None
        if identity is not None:
            self._emit_event(
                ModelRetryEvent(
                    provider=identity[1],
                    model=identity[0],
                    retry_attempt=call.resends,
                    max_retries=self._guard.max_retries,
                    kind=failure.kind.value,
                    delay_seconds=wait,
                )
            )
        await asyncio.sleep(wait)
        return True

    def _gated(self, read: Callable[[], _Read], doing: str = "be gated") -> _Read:
        """Run read; a raw failure of the adapter's declarations is refused typed."""
        try:
            return read()
        except Exception as exc:  # noqa: BLE001 - declarations are adapter code
            if exact_isinstance(exc, FairlibError):
                raise
            raise ConfigurationError(
                f"{type_name(self._adapter)} could not {doing}: "
                f"{exception_type_name(exc)}: {exception_text(exc)}"
            ) from exc

    def _request(
        self, messages: List[Message], options: Dict[str, Any]
    ) -> ModelRequest:
        """Run the gates, in order, and return the request they settled."""
        return self._gated(lambda: self._settled(messages, options))

    def _settled(
        self, messages: List[Message], options: Dict[str, Any]
    ) -> ModelRequest:
        adapter = self._adapter
        check_context_window_usage(adapter, messages)
        enforce_model_capability(self, self._buses(), self._emit_event)
        call = canonical_option_names(options, f"{type_name(adapter)} call options")
        tools = call.pop("tools", ())
        if not exact_isinstance(tools, (list, tuple)):
            raise ConfigurationError(
                f"The tools keyword is {type_name(tools)}; expected a list or tuple."
            )
        if tools and not declared_capabilities(adapter).tool_calling:
            raise ConfigurationError(
                f"{type_name(adapter)} does not declare tool_calling, so a call "
                "carries no tools."
            )
        checked = checked_call_options(adapter, call)
        schema = call_response_schema(adapter, checked)
        merged = merged_option_layers(
            adapter, self._options, options_under_neutral_names(adapter, checked)
        )
        checked_messages(adapter, messages)
        refuse_undeclared_media(adapter, messages)
        texts = control_text_pattern(adapter, self._control_texts)
        self._control_texts = texts
        return ModelRequest(
            tuple(neutral_messages(adapter, texts[1], messages)),
            tools=tools,
            options=merged,
            capture=self.capture_rendered_prompt and self._observed(),
            response_schema=schema,
            request_digest=request_digest(messages),
        )

    def _provider(self) -> Optional[str]:
        """The provider tag a failure carries; None when the adapter cannot state one."""
        identity = self._invocation_identity
        if identity is not None:
            return identity[1]
        try:
            return resolve_model_identity(self._adapter.describe_config)[1]
        except Exception as exc:  # noqa: BLE001 - adapter code, on a failure's path
            logger.warning(
                "the adapter could not state its provider: %s", exception_text(exc)
            )
            return None

    def _prepared(self, request: ModelRequest, *, stream: bool) -> PreparedRequest:
        """The adapter's prepared request; a raw failure is refused typed."""
        try:
            prepared = self._adapter.prepare(request, stream=stream)
        except Exception as exc:  # noqa: BLE001 - adapter code is not trusted to be typed
            if exact_isinstance(exc, FairlibError):
                raise
            raise AdapterError(
                f"{type_name(self._adapter)}.prepare failed: "
                f"{exception_type_name(exc)}: {exception_text(exc)}",
                provider=self._provider(),
            ) from exc
        if not exact_isinstance(prepared, PreparedRequest):
            raise AdapterError(
                f"{type_name(self._adapter)}.prepare returned "
                f"{type_name(prepared)}, not a PreparedRequest.",
                provider=self._provider(),
            )
        return prepared

    def _captured(
        self, request: ModelRequest, prepared: PreparedRequest
    ) -> Optional[str]:
        """The payload's text when capture is on and a bus can read it."""
        if request.capture and self._observed():
            return _payload_text(prepared.payload)
        return None

    def _refusal(self, reason: str, raw_output: Optional[str] = None) -> AdapterError:
        return AdapterError(
            f"{type_name(self._adapter)}.generate broke the contract: {reason}",
            raw_output=raw_output,
            provider=self._provider(),
        )

    async def _chunks(
        self,
        request: ModelRequest,
        joined: _Joined,
        call: GuardedCall,
        *,
        stream: bool,
    ) -> AsyncGenerator[Message, None]:
        """Drive one call: yield a stream's chunks and leave the reply on joined.

        Whatever the attempts, it runs prepare once and publishes the request event
        once. With capture off no RenderedPrompt may come, so the event goes out before
        generate runs. Under capture it goes at the first event of any attempt or when
        the call ends without one. The event carries request_digest, the call's one
        digest, as the invocation does. This loop is the one place generate is resent.
        """
        prepared = self._prepared(request, stream=stream)
        published = False

        def publish(rendered: Optional[str] = None) -> None:
            nonlocal published
            if not published:
                if rendered is None:
                    rendered = self._captured(request, prepared)
                published = True
                self._emit_request(request, prepared.roles, rendered)

        if not request.capture:
            publish()
        final = False
        try:
            while True:
                attempt = self._guard.stream_async(
                    lambda: self._attempt(prepared.payload, request, joined, publish),
                    operation="the streamed request" if stream else "the request",
                    call=call,
                )
                try:
                    async with aclosing(attempt):
                        async for delta in attempt:
                            if exact_isinstance(delta, UsageDelta):
                                final = True
                            chunk = _chunk(delta) if stream else None
                            if chunk is not None:
                                final = True
                                yield chunk
                    return
                except DegradedResponse as failure:
                    if final or not await self._waited_to_resend(failure, call):
                        _carry_usage(failure, joined.usage)
                        raise
                    joined.start_over()
        finally:
            publish()

    async def _attempt(
        self,
        payload: object,
        request: ModelRequest,
        joined: _Joined,
        publish: Callable[..., None],
    ) -> AsyncGenerator[_Delta, None]:
        """One transport call: yield its deltas, and close the adapter's iterator.

        A FairlibEvent the adapter yields goes to the call's buses as it comes, and it
        is no first event, so a RenderedPrompt may still follow it.
        """
        finished: Optional[ModelFinished] = None
        iterator: Optional[AsyncIterator[Any]] = None
        first = True
        try:
            iterator = self._adapter.generate(payload)
            async for event in iterator:
                if finished is not None:
                    raise self._refusal(
                        f"a {type_name(event)} came after the ModelFinished."
                    )
                if exact_isinstance(event, FairlibEvent):
                    self._emit_event(cast(FairlibEvent, event))
                    continue
                if exact_isinstance(event, RenderedPrompt):
                    if not first:
                        raise self._refusal(
                            "a RenderedPrompt comes first, before any other event."
                        )
                    if not request.capture:
                        raise self._refusal(
                            "a RenderedPrompt came with capture off on the request."
                        )
                    publish(event.text)
                    first = False
                    continue
                if not exact_isinstance(event, _EVENT_TYPES):
                    raise self._refusal(f"it yielded a {type_name(event)}, no event.")
                publish()
                first = False
                if exact_isinstance(event, ModelFinished):
                    finished = event
                else:
                    delta = cast(_Delta, event)
                    joined.add(delta)
                    yield delta
            if finished is None:
                raise self._refusal("it ended with no ModelFinished.")
            joined.finish(finished, self._refusal)
        except Exception as exc:  # noqa: BLE001 - adapter code is not trusted to be typed
            if exact_isinstance(exc, FairlibError):
                raise
            raise DegradedResponse.classify(exc, provider=self._provider()) from exc
        finally:
            if iterator is not None:
                await _closed(iterator)


async def _closed(iterator: AsyncIterator[Any]) -> None:
    """Close the adapter's iterator; a close that fails never masks the call's outcome."""
    close = getattr(iterator, "aclose", None)
    if close is None:
        return
    try:
        await close()
    except Exception as exc:  # noqa: BLE001 - adapter code, on the way out
        logger.warning(
            "closing the adapter's generate failed: %s: %s",
            exception_type_name(exc),
            exception_text(exc),
        )
