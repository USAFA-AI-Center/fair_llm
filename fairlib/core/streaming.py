# <NOT_REVIEWED>
"""Consume a streaming model call into typed bus events.

consume_model_stream is the one implementation behind every streaming model
call (planner turns and the validator rewrite), so the event contract of one
start, contiguous chunk deltas, and exactly one end is written once.
"""

import asyncio
import functools
import itertools
from enum import Enum
from typing import (
    Any,
    Callable,
    Dict,
    Final,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Tuple,
)

from fairlib.core.budget import CostBudget, budget_step_off_loop, require_cost_budget
from fairlib.core.errors import AdapterError, ConfigurationError, DegradedResponse
from fairlib.core.events import (
    FairlibEvent,
    ModelStreamChunkEvent,
    ModelStreamEndEvent,
    ModelStreamStartEvent,
    StreamFinishReason,
    StreamSource,
)
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.planner import ReplyFormat
from fairlib.core.message import Message, Usage
from fairlib.core.model_invocation import (
    DIGEST_UNAVAILABLE,
    StreamBudgetHold,
    failure_usage,
    reply_usage,
    request_digest,
    reserved_usd,
    resolve_model_identity,
    stream_budget_scope,
)

# Process-wide monotonic stream ids; next() on itertools.count is atomic under CPython.
_STREAM_IDS = itertools.count(1)


class _StreamEnd(Enum):
    """The single value that marks a stream with nothing left to yield."""

    EXHAUSTED = "exhausted"


# Loop sentinel distinct from any yielded value, so a yielded None cannot end the stream early.
_STREAM_EXHAUSTED: Final = _StreamEnd.EXHAUSTED


class StreamResult(NamedTuple):
    """What a consumed stream produced: the joined text and the usage record, if any.

    usage is the provider usage record carried by the stream's final chunk
    (or by the replayed reply of a simulated stream); None when the adapter
    reports none on its streaming path.
    """

    text: str
    usage: Optional[Usage]


def _stream_budget_release(budget: "CostBudget", amount: float) -> None:
    if amount <= 0.0:
        return
    with budget.ledger_fail_soft("stream release"):
        budget.release_reservation(amount)


def _stream_budget_hand_back(budget: "CostBudget", answer: object) -> None:
    """Release a reservation whose answer the stream never received."""
    try:
        amount = reserved_usd(answer)
    except ConfigurationError:
        # A refused answer states no amount, so there is none to hand back.
        return
    _stream_budget_release(budget, amount)


def _stream_budget_consume(
    budget: "CostBudget", amount: float, usage: Optional[Usage]
) -> None:
    if amount <= 0.0 and usage is None:
        return
    with budget.ledger_fail_soft("stream settle"):
        budget.consume_reservation(amount, usage)


def _stream_budget_settle(
    budget: "CostBudget", hold: StreamBudgetHold, usage: Optional[Usage]
) -> None:
    """Charge the streamed call's usage once, against whichever party owns its reservation.

    Taking the hold resolves ownership before the stream decides whether
    to settle: once taken it is no longer the stream's to claim, so the
    decision reads a settled owner rather than a snapshot a claim running
    in another thread can invalidate between the two calls. A
    ModelInvocation that claimed the hold inside the stream settles the
    call itself (usage None => estimate floor).
    """
    reserved = hold.take()
    if reserved > 0.0:
        _stream_budget_consume(budget, reserved, usage)
    elif not hold.claimed and usage is not None:
        with budget.ledger_fail_soft("stream settle_usage"):
            budget.settle_usage(usage)


def _failed_stream_charge(
    billed: Optional[Usage], seen: Optional[Usage]
) -> Tuple[bool, Optional[Usage]]:
    """Whether a stream that failed typed is charged, and the usage it is charged.

    billed is the usage the failure carries (a reply the provider billed and
    the adapter refused); it is charged when present. Otherwise the last
    usage the stream yielded is the provider's count so far: charged as it
    is when it holds a token count, and as no usage (the reserve floor) when
    it holds none. A stream that yielded no usage is released uncharged.
    """
    if billed is not None:
        return True, billed
    if seen is None:
        return False, None
    if seen.prompt_tokens is None and seen.completion_tokens is None:
        return True, None
    return True, seen


async def consume_model_stream(
    llm: AbstractChatModel,
    messages: List[Message],
    *,
    events: Optional[AbstractEventBus],
    source: StreamSource,
    step: Optional[int] = None,
    generation_options: Optional[Mapping[str, Any]] = None,
    reply_format: Optional[ReplyFormat] = None,
) -> StreamResult:
    """Consume llm.astream to exhaustion, emitting typed stream events, and return the result.

    generation_options are the call's options (max_tokens, temperature,
    response_schema, ...), forwarded to the adapter as keyword arguments on
    the stream, or on the one-shot call a simulated stream replays.
    reply_format is the wire format the caller asked the model to write;
    the start event carries it, so a consumer picks the stream's filter
    from the event (None when the caller states none).

    When events is None the model is still consumed via astream but nothing
    is emitted. The start event fires once the first chunk attempt resolves
    whether the adapter streams natively; a call that fails before that emits
    nothing. After a start, exactly one end event follows on every path.
    Chunk events carry non-empty text deltas only.

    An adapter that raises NotImplementedError before the first chunk is
    replayed via ainvoke as a single chunk with simulated=True; raised after
    the first chunk it propagates, since a replay would invoke the model
    twice. A mid-stream DegradedResponse emits end(DEGRADED), discards the
    partial text, and propagates. A DegradedResponse carrying the usage of
    a reply the provider billed (a refusal) is charged to the budget as a
    completed stream is, before or after the start event, and an end event
    that follows carries that usage. One that carries none, raised after
    the stream yielded usage (a content-less partial chunk, the per-chunk
    deadline passing after one included), is charged the last usage the
    stream yielded, or the reserve floor when that usage holds no token
    count. The DEGRADED end event carries what the stream was charged and
    is the record of a failed stream's charge: the usage charged, the
    usage with no token count when the reserve floor was charged, and None
    only when the stream was released uncharged. DegradedResponse.usage
    stays the adapter's record of a billed reply it refused. The start event
    fires on the first chunk, which can be a usage chunk with no content.
    Cancellation emits end(CANCELLED), charges nothing, and re-raises; any
    other exception emits end(ERROR) and propagates unwrapped.

    A CostBudget bound on the model reserves before provider I/O. Native
    streams settle usage here; simulated streams release the stream reserve
    and let ainvoke's ModelInvocation own reserve/settle. An adapter whose
    astream opens a ModelInvocation of its own for the same request (a
    stream built on its one-shot call) adopts the reservation through
    StreamBudgetHold, so that call is charged once.

    A non-None budget must be a CostBudget (including subclasses); any other
    type raises ConfigurationError before reservation or provider I/O.

    When events is not None, the start and end events carry the model's
    model_name and provider, resolved from describe_config through
    resolve_model_identity, and the request digest, which equals the
    stream's ModelRequestEvent digest. A description that cannot supply the
    identity raises ConfigurationError before the model is called, the same
    refusal bind_event_bus makes. With events None nothing is resolved.
    """
    # Models without a cost_budget attribute stream without budget accounting.
    budget = require_cost_budget(getattr(llm, "cost_budget", None))
    options: Dict[str, Any] = dict(generation_options or {})
    stream_id = next(_STREAM_IDS)
    identity: Dict[str, Any] = {}
    if events is not None:
        model_name, provider = resolve_model_identity(lambda: llm.describe_config())
        identity = {"model_name": model_name, "provider": provider}
    reserved = 0.0
    if budget is not None:
        # The reservation runs off the event loop (its day-ledger write
        # fsyncs); one a cancellation keeps from the caller is handed back.
        reserved = reserved_usd(
            await budget_step_off_loop(
                budget,
                lambda: budget.reserve_before_model(llm, messages),
                undo=lambda answer: _stream_budget_hand_back(budget, answer),
            )
        )
    digest = (
        request_digest(messages)
        if budget is not None or events is not None
        else DIGEST_UNAVAILABLE
    )
    if events is not None:
        identity["request_digest"] = digest
    hold = StreamBudgetHold(budget, reserved, digest)

    def _emit(event: FairlibEvent) -> None:
        if events is not None:
            events.emit(event)

    try:
        with stream_budget_scope(hold):
            return await _consume_model_stream_body(
                llm,
                messages,
                options=options,
                stream_id=stream_id,
                source=source,
                step=step,
                emit=_emit,
                budget=budget,
                hold=hold,
                start_event=functools.partial(
                    ModelStreamStartEvent, reply_format=reply_format, **identity
                ),
                end_event=functools.partial(ModelStreamEndEvent, **identity),
            )
    finally:
        if budget is not None:
            await budget_step_off_loop(
                budget, lambda: _stream_budget_release(budget, hold.take())
            )


async def _consume_model_stream_body(
    llm: AbstractChatModel,
    messages: List[Message],
    *,
    options: Dict[str, Any],
    stream_id: int,
    source: StreamSource,
    step: Optional[int],
    emit: Callable[[FairlibEvent], None],
    budget: Optional["CostBudget"],
    hold: StreamBudgetHold,
    start_event: Callable[..., ModelStreamStartEvent],
    end_event: Callable[..., ModelStreamEndEvent],
) -> StreamResult:
    first_chunk: Message | _StreamEnd
    try:
        iterator = llm.astream(messages, **options)
        try:
            first_chunk = await iterator.__anext__()
        except StopAsyncIteration:
            first_chunk = _STREAM_EXHAUSTED
    except DegradedResponse as exc:
        # Before any start event; a billed reply's usage is still charged.
        billed = failure_usage(exc)
        if budget is not None and billed is not None:
            await budget_step_off_loop(
                budget, lambda: _stream_budget_settle(budget, hold, billed)
            )
        raise
    except NotImplementedError:
        # The replay is a call of its own: taking the reservation back
        # retires the hold, so ainvoke's ModelInvocation reserves and is
        # gated for the replay instead of adopting a hold with nothing in it.
        if budget is not None:
            await budget_step_off_loop(
                budget, lambda: _stream_budget_release(budget, hold.take())
            )
        # Simulated mode: the start precedes the replay call so a replay
        # failure still closes the stream with an end event.
        emit(start_event(stream_id=stream_id, source=source, step=step, simulated=True))
        try:
            response = await llm.ainvoke(messages, **options)
        except asyncio.CancelledError:
            emit(
                end_event(
                    stream_id=stream_id,
                    source=source,
                    finish_reason=StreamFinishReason.CANCELLED,
                    chunk_count=0,
                    total_chars=0,
                    step=step,
                    simulated=True,
                )
            )
            raise
        except DegradedResponse:
            emit(
                end_event(
                    stream_id=stream_id,
                    source=source,
                    finish_reason=StreamFinishReason.DEGRADED,
                    chunk_count=0,
                    total_chars=0,
                    step=step,
                    simulated=True,
                )
            )
            raise
        except Exception:
            emit(
                end_event(
                    stream_id=stream_id,
                    source=source,
                    finish_reason=StreamFinishReason.ERROR,
                    chunk_count=0,
                    total_chars=0,
                    step=step,
                    simulated=True,
                )
            )
            raise
        text = response.content if isinstance(response.content, str) else ""
        usage = reply_usage(response)
        chunk_count = 0
        if text:
            emit(
                ModelStreamChunkEvent(
                    stream_id=stream_id,
                    source=source,
                    text=text,
                    chunk_index=0,
                    step=step,
                )
            )
            chunk_count = 1
        emit(
            end_event(
                stream_id=stream_id,
                source=source,
                finish_reason=StreamFinishReason.COMPLETED,
                chunk_count=chunk_count,
                total_chars=len(text),
                step=step,
                simulated=True,
                usage=usage,
            )
        )
        return StreamResult(text, usage)

    emit(start_event(stream_id=stream_id, source=source, step=step))

    parts: List[str] = []
    chunk_count = 0
    usage = None
    try:
        try:
            chunk = first_chunk
            while chunk is not _STREAM_EXHAUSTED:
                # A chunk without a content attribute is a malformed adapter
                # chunk and closes the stream with a typed AdapterError rather
                # than silently truncating the response.
                try:
                    content = chunk.content
                except AttributeError as exc:
                    raise AdapterError(
                        "astream yielded a chunk with no content "
                        "attribute; the stream is closed rather than "
                        "silently truncating the response.",
                        raw_output=repr(chunk),
                    ) from exc
                # Usage rides on content-less partial chunks and on the
                # final chunk; each is cumulative, so the last one seen is
                # the stream's count so far and the final one its record.
                chunk_usage = reply_usage(chunk)
                if chunk_usage is not None:
                    usage = chunk_usage
                if isinstance(content, str) and content:
                    parts.append(content)
                    event = ModelStreamChunkEvent(
                        stream_id=stream_id,
                        source=source,
                        text=content,
                        chunk_index=chunk_count,
                        step=step,
                    )
                    # Counted before the emit so chunk_count stays accurate if
                    # a subscriber lets a BaseException escape mid-delivery.
                    chunk_count += 1
                    emit(event)
                try:
                    chunk = await iterator.__anext__()
                except StopAsyncIteration:
                    chunk = _STREAM_EXHAUSTED
        finally:
            # Close the generator so adapter cleanup runs when a consumer-side
            # failure abandons it between yields; a close error never masks
            # the propagating cause.
            aclose = getattr(iterator, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except BaseException:  # noqa: BLE001 - close is best-effort
                    pass
    except asyncio.CancelledError:
        emit(
            end_event(
                stream_id=stream_id,
                source=source,
                finish_reason=StreamFinishReason.CANCELLED,
                chunk_count=chunk_count,
                total_chars=0,
                step=step,
            )
        )
        raise
    except DegradedResponse as exc:
        # A failure carrying a billed reply's usage (a refusal the adapter
        # raised) is charged as a completed stream is. A failure after the
        # provider reported usage (a partial, or the per-chunk deadline
        # passing after one) is charged the last usage seen; one with no
        # token count charges the reserve floor. Any other failure releases.
        settle, charge = _failed_stream_charge(failure_usage(exc), usage)
        if budget is not None and settle:
            await budget_step_off_loop(
                budget, lambda: _stream_budget_settle(budget, hold, charge)
            )
        emit(
            end_event(
                stream_id=stream_id,
                source=source,
                finish_reason=StreamFinishReason.DEGRADED,
                chunk_count=chunk_count,
                total_chars=0,
                step=step,
                # A floor charge is recorded as the count-less usage it was
                # charged on, so None stays the mark of a release.
                usage=usage if settle and charge is None else charge,
            )
        )
        raise
    except Exception:
        emit(
            end_event(
                stream_id=stream_id,
                source=source,
                finish_reason=StreamFinishReason.ERROR,
                chunk_count=chunk_count,
                total_chars=0,
                step=step,
            )
        )
        raise

    text = "".join(parts)
    emit(
        end_event(
            stream_id=stream_id,
            source=source,
            finish_reason=StreamFinishReason.COMPLETED,
            chunk_count=chunk_count,
            total_chars=len(text),
            step=step,
            usage=usage,
        )
    )
    if budget is not None:
        await budget_step_off_loop(
            budget, lambda: _stream_budget_settle(budget, hold, usage)
        )
    return StreamResult(text, usage)
