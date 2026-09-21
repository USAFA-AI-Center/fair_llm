"""Consume a streaming model call into typed bus events.

consume_model_stream is the one implementation behind every streaming model
call (planner turns and the validator rewrite), so the event contract of one
start, contiguous chunk deltas, and exactly one end is written once.
"""

import asyncio
import itertools
from enum import Enum
from typing import Any, Callable, Dict, Final, List, Mapping, NamedTuple, Optional

from fairlib.core.errors import AdapterError, DayLedgerBusyError, DegradedResponse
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
from fairlib.core.limits import exception_text, exception_type_name, optional_float
from fairlib.core.log import get_logger
from fairlib.core.message import Message, Usage
from fairlib.core.model_invocation import (
    DIGEST_UNAVAILABLE,
    StreamBudgetHold,
    reply_usage,
    request_digest,
    stream_budget_scope,
)

# Process-wide monotonic stream ids; next() on itertools.count is atomic under CPython.
_STREAM_IDS = itertools.count(1)


class _StreamEnd(Enum):
    """The single value that marks a stream with nothing left to yield."""

    EXHAUSTED = "exhausted"


# Loop sentinel distinct from any yielded value, so a yielded None cannot end the stream early.
_STREAM_EXHAUSTED: Final = _StreamEnd.EXHAUSTED

logger = get_logger(__name__)


class StreamResult(NamedTuple):
    """What a consumed stream produced: the joined text and the usage record, if any.

    usage is the provider usage record carried by the stream's final chunk
    (or by the replayed reply of a simulated stream); None when the adapter
    reports none on its streaming path.
    """

    text: str
    usage: Optional[Usage]


def _stream_budget_release(budget: object, amount: float) -> None:
    if amount <= 0.0:
        return
    release = getattr(budget, "release_reservation", None)
    if not callable(release):
        return
    try:
        release(amount)
    except DayLedgerBusyError as exc:
        logger.warning(
            "CostBudget stream release deferred on busy day ledger: %s: %s",
            exception_type_name(exc),
            exception_text(exc),
        )
    except Exception as exc:  # noqa: BLE001 - must not mask stream/provider error
        logger.warning(
            "CostBudget stream release failed; marking ledger unusable: %s: %s",
            exception_type_name(exc),
            exception_text(exc),
        )
        mark = getattr(budget, "mark_ledger_unusable", None)
        if callable(mark):
            mark(exc)


def _stream_budget_consume(budget: object, amount: float, usage: object) -> None:
    if amount <= 0.0 and usage is None:
        return
    consume = getattr(budget, "consume_reservation", None)
    if callable(consume):
        try:
            consume(amount, usage)
        except DayLedgerBusyError as exc:
            logger.warning(
                "CostBudget stream settle deferred on busy day ledger: %s: %s",
                exception_type_name(exc),
                exception_text(exc),
            )
        except Exception as exc:  # noqa: BLE001 - must not discard paid stream
            logger.warning(
                "CostBudget stream settle failed; marking ledger unusable: %s: %s",
                exception_type_name(exc),
                exception_text(exc),
            )
            mark = getattr(budget, "mark_ledger_unusable", None)
            if callable(mark):
                mark(exc)
        return
    _stream_budget_release(budget, amount)
    settle = getattr(budget, "settle_usage", None)
    if callable(settle) and usage is not None:
        try:
            settle(usage)
        except DayLedgerBusyError as exc:
            logger.warning(
                "CostBudget stream settle_usage deferred on busy day ledger: %s: %s",
                exception_type_name(exc),
                exception_text(exc),
            )
        except Exception as exc:  # noqa: BLE001 - must not discard paid stream
            logger.warning(
                "CostBudget stream settle_usage failed; marking ledger unusable: %s: %s",
                exception_type_name(exc),
                exception_text(exc),
            )
            mark = getattr(budget, "mark_ledger_unusable", None)
            if callable(mark):
                mark(exc)


async def consume_model_stream(
    llm: AbstractChatModel,
    messages: List[Message],
    *,
    events: Optional[AbstractEventBus],
    source: StreamSource,
    step: Optional[int] = None,
    generation_options: Optional[Mapping[str, Any]] = None,
) -> StreamResult:
    """Consume llm.astream to exhaustion, emitting typed stream events, and return the result.

    generation_options are the call's provider-neutral generation options
    (max_tokens, temperature, ...), forwarded to the adapter as keyword
    arguments on the stream, or on the one-shot call a simulated stream
    replays.

    When events is None the model is still consumed via astream but nothing
    is emitted. The start event fires once the first chunk attempt resolves
    whether the adapter streams natively; a call that fails before that emits
    nothing. After a start, exactly one end event follows on every path.
    Chunk events carry non-empty text deltas only.

    An adapter that raises NotImplementedError before the first chunk is
    replayed via ainvoke as a single chunk with simulated=True; raised after
    the first chunk it propagates, since a replay would invoke the model
    twice. A mid-stream DegradedResponse emits end(DEGRADED), discards the
    partial text, and propagates. Cancellation emits end(CANCELLED) and
    re-raises; any other exception emits end(ERROR) and propagates unwrapped.

    A CostBudget bound on the model reserves before provider I/O. Native
    streams settle usage here; simulated streams release the stream reserve
    and let ainvoke's ModelInvocation own reserve/settle. An adapter whose
    astream opens a ModelInvocation of its own for the same request (a
    stream built on its one-shot call) adopts the reservation through
    StreamBudgetHold, so that call is charged once.
    """
    options: Dict[str, Any] = dict(generation_options or {})
    stream_id = next(_STREAM_IDS)
    budget = getattr(llm, "cost_budget", None)
    reserved = 0.0
    reserve = (
        getattr(budget, "reserve_before_model", None) if budget is not None else None
    )
    if callable(reserve):
        reserved = max(0.0, optional_float(reserve(llm, messages)) or 0.0)
    digest = request_digest(messages) if budget is not None else DIGEST_UNAVAILABLE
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
            )
    finally:
        if budget is not None:
            _stream_budget_release(budget, hold.take())


async def _consume_model_stream_body(
    llm: AbstractChatModel,
    messages: List[Message],
    *,
    options: Dict[str, Any],
    stream_id: int,
    source: StreamSource,
    step: Optional[int],
    emit: Callable[[FairlibEvent], None],
    budget: Optional[object],
    hold: StreamBudgetHold,
) -> StreamResult:
    first_chunk: Message | _StreamEnd
    try:
        iterator = llm.astream(messages, **options)
        try:
            first_chunk = await iterator.__anext__()
        except StopAsyncIteration:
            first_chunk = _STREAM_EXHAUSTED
    except NotImplementedError:
        # The replay is a call of its own: taking the reservation back
        # retires the hold, so ainvoke's ModelInvocation reserves and is
        # gated for the replay instead of adopting a hold with nothing in it.
        if budget is not None:
            _stream_budget_release(budget, hold.take())
        # Simulated mode: the start precedes the replay call so a replay
        # failure still closes the stream with an end event.
        emit(
            ModelStreamStartEvent(
                stream_id=stream_id, source=source, step=step, simulated=True
            )
        )
        try:
            response = await llm.ainvoke(messages, **options)
        except asyncio.CancelledError:
            emit(
                ModelStreamEndEvent(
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
                ModelStreamEndEvent(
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
                ModelStreamEndEvent(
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
            ModelStreamEndEvent(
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

    emit(ModelStreamStartEvent(stream_id=stream_id, source=source, step=step))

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
                # The usage record rides on the final chunk of a stream
                # that reports one; the last chunk carrying it wins.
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
            ModelStreamEndEvent(
                stream_id=stream_id,
                source=source,
                finish_reason=StreamFinishReason.CANCELLED,
                chunk_count=chunk_count,
                total_chars=0,
                step=step,
            )
        )
        raise
    except DegradedResponse:
        emit(
            ModelStreamEndEvent(
                stream_id=stream_id,
                source=source,
                finish_reason=StreamFinishReason.DEGRADED,
                chunk_count=chunk_count,
                total_chars=0,
                step=step,
            )
        )
        raise
    except Exception:
        emit(
            ModelStreamEndEvent(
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
        ModelStreamEndEvent(
            stream_id=stream_id,
            source=source,
            finish_reason=StreamFinishReason.COMPLETED,
            chunk_count=chunk_count,
            total_chars=len(text),
            step=step,
            usage=usage,
        )
    )
    # Taking the hold resolves ownership before the stream decides whether
    # to settle: once taken it is no longer the stream's to claim, so the
    # decision reads a settled owner rather than a snapshot a claim running
    # in another thread can invalidate between the two calls. A
    # ModelInvocation that claimed the hold inside the stream settles this
    # call itself (usage None => estimate floor).
    if budget is not None:
        reserved = hold.take()
        if reserved > 0.0:
            _stream_budget_consume(budget, reserved, usage)
        elif not hold.claimed and usage is not None:
            settle = getattr(budget, "settle_usage", None)
            if callable(settle):
                settle(usage)
    return StreamResult(text, usage)
