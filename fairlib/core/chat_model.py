# <NOT_REVIEWED>
"""ChatModel, the concrete owner that drives one AbstractModelAdapter.

An adapter states a provider's payload and makes its one transport call.
ChatModel does the rest: it gates and settles the request, publishes the request
event, joins the deltas, refuses a stream that breaks the contract, types a raw
failure and closes the adapter's iterator, so an adapter needs no helper and no
ordering rule. Callers typed against AbstractChatModel use it unchanged.
"""

import contextvars
import dataclasses
import json
import queue
from contextlib import aclosing
from enum import Enum
from typing import (
    Any,
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Pattern,
    Tuple,
    TypeVar,
    Union,
    cast,
)

from fairlib.core._model_gates import (
    call_response_schema,
    check_context_window_usage,
    checked_call_options,
    checked_messages,
    checked_persisted_options,
    control_text_pattern,
    enforce_model_capability,
    merged_option_layers,
    neutral_messages,
    options_under_neutral_names,
    refuse_images_without_vision,
)
from fairlib.core._sync_worker import Worker, abandon, run_sync, wait_for
from fairlib.core.errors import (
    AdapterError,
    ConfigurationError,
    DegradedResponse,
    FairlibError,
)
from fairlib.core.events import FairlibEvent
from fairlib.core.generation_options import canonical_option_names
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.model_adapter import AbstractModelAdapter
from fairlib.core.json_utils import plain_data
from fairlib.core.limits import (
    exact_isinstance,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.message import (
    Block,
    Message,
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
    ModelInvocation,
    request_digest,
    resolve_model_identity,
)
from fairlib.core.tool_declarations import checked_egress_pairs
from fairlib.core.types import ModelCapabilities, ModelDescription

logger = get_logger(__name__)

_Read = TypeVar("_Read")
_Delta = Union[TextDelta, ThinkingDelta, ToolCallDelta, UsageDelta]
_EVENT_TYPES = (TextDelta, ThinkingDelta, ToolCallDelta, UsageDelta, ModelFinished)


class _StreamEnd(Enum):
    """The value that ends a sync stream's queue."""

    END = "end"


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
        self._text: List[str] = []
        self._thinking: List[str] = []
        self._calls: Dict[str, Tuple[List[str], List[str]]] = {}
        self._usage: Optional[Usage] = None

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
            self._usage = delta.usage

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
        elif reply.usage is None and self._usage is not None:
            reply = dataclasses.replace(reply, usage=self._usage)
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


class ChatModel(AbstractChatModel):
    """Drives one AbstractModelAdapter, so implementing only its members gives a full model.

    Pass an adapter: ChatModel(MyAdapter()). One instance serves concurrent calls.
    Each call runs the gates, builds a ModelRequest, asks the adapter's prepare for
    the payload, iterates its generate, and returns the Message of its
    ModelFinished, filled from the deltas it does not hold. A stream yields a
    Message per text or thinking delta, one with no content per UsageDelta, and a
    last chunk with the usage and any tool calls.

    Every call first awaits the adapter's settle, so the gates read what it settled.
    A raw failure of it becomes a provider-tagged DegradedResponse of its kind. A
    failed settle on ainvoke or invoke publishes one failed ModelInvocationEvent with
    the digest DIGEST_UNAVAILABLE and a message count of 0, publishes no
    ModelRequestEvent, and runs no budget accounting, so a budget out of room does
    not hide the failure.

    The gates run on every entry before prepare, in this order: the context-window
    warning, the capability gate, the option rule over the run's and the call's
    options and the adapter's declared provider names and synonyms, the response
    schema's value and dialect, the merge with the construction options, the
    message roles and tool turns, the media the capabilities declare, and the
    control-token neutralizing. A refused request reaches no transport and publishes
    no ModelRequestEvent or ModelInvocationEvent, and one the capability gate refuses
    publishes one CapabilityDeniedEvent on every bound bus. On the four entries it
    reserves no budget; a stream consumed through consume_model_stream reserves
    first and releases what it reserved, charging nothing.
    A refusal is a ConfigurationError or CapabilityDeniedError, and a raw failure
    of an adapter's declaration while the gates read it is a ConfigurationError.

    options holds what the model was built with. It is checked once, here, by the
    same option rule, which also refuses a credential and a per-call option, and
    each call merges it with its own. Its names go to describe_config.

    capture_rendered_prompt, off by default, makes ModelRequestEvent.rendered carry
    the text the adapter renders, or else its prepared payload as JSON text, so
    capture works on every adapter, remote included. ModelRequest.capture is True only
    while a bus is bound, since with no bus nobody reads the text and an adapter that
    renders would send a request for nothing.

    An adapter has no bus: a FairlibEvent its generate yields is published on every
    bound bus and reaches no caller.

    A raw exception out of generate becomes a provider-tagged DegradedResponse and
    one out of prepare a provider-tagged AdapterError; a FairlibError passes as
    raised and a cancellation passes through. A stream with no ModelFinished, a
    value after the finish, a RenderedPrompt out of place, or anything that is no
    event is refused with AdapterError. The adapter's iterator is closed on every
    path. The event and accounting duties are those of AbstractChatModel.

    A call is charged to the CostBudget in force where it is made (cost_budget_scope,
    which an agent's run opens). The model holds no budget, so agents sharing it hold
    budgets of their own. network_egress states the adapter's transport targets.

    Raises:
        ConfigurationError: When adapter is not an AbstractModelAdapter,
            capture_rendered_prompt is not a bool, or options breaks the option rule.
    """

    def __init__(
        self,
        adapter: AbstractModelAdapter,
        *,
        options: Optional[Mapping[str, Any]] = None,
        capture_rendered_prompt: bool = False,
    ) -> None:
        if not exact_isinstance(adapter, AbstractModelAdapter):
            raise ConfigurationError(
                f"ChatModel drives an AbstractModelAdapter; got {type_name(adapter)}."
            )
        self._adapter = adapter
        self._init_capture_rendered_prompt(capture_rendered_prompt)
        self._control_texts: Optional[Tuple[frozenset, Optional[Pattern[str]]]] = None
        self._options = self._gated(
            lambda: plain_data(
                options_under_neutral_names(
                    adapter,
                    checked_persisted_options(
                        adapter, {} if options is None else options
                    ),
                )
            )
        )

    def get_model_capabilities(self) -> ModelCapabilities:
        return self._adapter.get_model_capabilities()

    def describe_config(self) -> ModelDescription:
        described = self._adapter.describe_config()
        held = self._capture_rendered_prompt_kwargs()
        if self._options:
            held["options"] = plain_data(self._options)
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
        return self._adapter.estimate_token_count(text)

    def control_token_texts(self) -> frozenset[str]:
        return self._adapter.control_token_texts()

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        return self._adapter.response_schema_refusal(schema)

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """Return the assistant's whole reply; see AbstractChatModel.ainvoke.

        A tools keyword holds the ToolSpec entries of ModelRequest.tools, and is
        refused on a model that does not declare tool_calling.
        """
        try:
            await self._adapter_settled()
        except FairlibError as failure:
            # No request was built and messages has passed no gate, so the block
            # is given none of them to read. Nothing was sent, so no budget is held
            # and the failure comes out whatever the budget says.
            async with ModelInvocation(
                self._emit_event if self._observed() else None,
                identity=self._invocation_identity,
                messages=[],
                llm=self,
                measured=(DIGEST_UNAVAILABLE, 0),
            ):
                raise failure
        request = self._request(messages, kwargs)
        measured = (request.request_digest, len(request.messages))
        async with self._invocation(messages, measured) as invocation:
            joined = _Joined()
            async with aclosing(self._deltas(request, joined, stream=False)) as deltas:
                async for _ in deltas:
                    pass
            return invocation.completed(joined.reply)

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        """Yield the reply as Message chunks; see AbstractChatModel.astream."""
        await self._adapter_settled()
        request = self._request(messages, kwargs)
        joined = _Joined()
        async with aclosing(self._deltas(request, joined, stream=True)) as deltas:
            async for delta in deltas:
                if exact_isinstance(delta, TextDelta) and delta.text:
                    yield Message.assistant(delta.text)
                elif exact_isinstance(delta, ThinkingDelta) and delta.text:
                    yield Message(
                        role="assistant", content=(ThinkingBlock(delta.text),)
                    )
                elif exact_isinstance(delta, UsageDelta):
                    yield Message.assistant("", usage=delta.usage)
        closing = joined.closing_chunk()
        if closing is not None:
            yield closing

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        """The sync entry: ainvoke, run to its end from synchronous code."""
        return run_sync(lambda: self.ainvoke(messages, **kwargs))

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        """The sync entry: astream, run on a thread and a loop of its own."""
        chunks: "queue.SimpleQueue[Union[Message, _StreamEnd]]" = queue.SimpleQueue()

        async def pump() -> None:
            try:
                async for chunk in self.astream(messages, **kwargs):
                    chunks.put(chunk)
            finally:
                chunks.put(_StreamEnd.END)

        worker = Worker(contextvars.copy_context(), pump())
        worker.start()
        try:
            while True:
                chunk = chunks.get()
                if chunk is _StreamEnd.END:
                    break
                yield chunk
        except BaseException:
            abandon(worker)
            raise
        wait_for(worker)

    async def _adapter_settled(self) -> None:
        """Await the adapter's settle; a raw failure is I/O, so it is classified."""
        try:
            await self._adapter.settle()
        except Exception as exc:  # noqa: BLE001 - adapter code is not trusted to be typed
            if exact_isinstance(exc, FairlibError):
                raise
            raise DegradedResponse.classify(exc, provider=self._provider()) from exc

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
        enforce_model_capability(self, self._bound_buses, self._emit_event)
        call = canonical_option_names(options, f"{type_name(adapter)} call options")
        tools = call.pop("tools", ())
        if not exact_isinstance(tools, (list, tuple)):
            raise ConfigurationError(
                f"The tools keyword is {type_name(tools)}; expected a list or tuple."
            )
        if tools and adapter.get_model_capabilities().tool_calling is not True:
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
        refuse_images_without_vision(adapter, messages)
        texts = control_text_pattern(adapter, self._control_texts)
        self._control_texts = texts
        return ModelRequest(
            tuple(neutral_messages(adapter, texts[1], messages)),
            tools=tools,
            options=merged,
            capture=self.capture_rendered_prompt is True and self._observed(),
            response_schema=schema,
            request_digest=request_digest(messages),
        )

    def _provider(self) -> Optional[str]:
        """The provider tag a failure carries; None when the adapter cannot state one."""
        identity = self._invocation_identity
        if identity is not None:
            return identity[1]
        try:
            return resolve_model_identity(self.describe_config)[1]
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

    async def _deltas(
        self,
        request: ModelRequest,
        joined: _Joined,
        *,
        stream: bool,
    ) -> AsyncGenerator[_Delta, None]:
        """Drive one call: yield its deltas and leave the reply on joined.

        It publishes the request event once and closes the adapter's iterator on
        every path. With capture off no RenderedPrompt may come, so the event goes
        out before generate runs. Under capture it goes at the first event or when
        generate ends without one. The event carries request_digest, the call's one
        digest, as the invocation does. A FairlibEvent the adapter yields goes to the
        bound buses as it comes, and it is no first event, so a RenderedPrompt may
        still follow it.
        """
        prepared = self._prepared(request, stream=stream)
        published = False

        def publish(rendered: Optional[str] = None) -> None:
            nonlocal published
            if not published:
                if rendered is None:
                    rendered = self._captured(request, prepared)
                published = True
                self._emit_request(
                    request.messages,
                    prepared.roles,
                    rendered,
                    response_schema=request.response_schema,
                    digest=request.request_digest,
                )

        if not request.capture:
            publish()
        finished: Optional[ModelFinished] = None
        iterator: Optional[AsyncIterator[Any]] = None
        first = True
        try:
            iterator = self._adapter.generate(prepared.payload)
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
            publish()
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
