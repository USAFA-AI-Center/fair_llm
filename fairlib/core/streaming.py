# <NOT_REVIEWED>
"""Consume a streaming model call into typed bus events.

consume_model_stream is the one implementation behind every streaming model
call (planner turns and the validator rewrite), so the event contract its
docstring states, a start, contiguous chunk deltas and an end, is written once.
"""

import asyncio
import functools
import itertools
from enum import Enum
from typing import (
    Any,
    Dict,
    Final,
    List,
    Mapping,
    NamedTuple,
    Optional,
)

from fairlib.core.budget import current_cost_budget
from fairlib.core.chat_model import ChatModel, checked_chat_model
from fairlib.core.errors import DegradedResponse
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    FairlibEvent,
    ModelStreamChunkEvent,
    ModelStreamEndEvent,
    ModelStreamStartEvent,
    StreamFinishReason,
    StreamSource,
)
from fairlib.core.message import Message, Usage
from fairlib.core.model_invocation import (
    failure_usage,
    reply_usage,
    request_digest,
    resolve_model_identity,
)
from fairlib.core.types import ReplyFormat

# Process-wide monotonic stream ids; next() on itertools.count is atomic under CPython.
_STREAM_IDS = itertools.count(1)


class _StreamEnd(Enum):
    """The single value that marks a stream with nothing left to yield."""

    EXHAUSTED = "exhausted"


# Loop sentinel distinct from any yielded value, so a yielded None cannot end the stream early.
_STREAM_EXHAUSTED: Final = _StreamEnd.EXHAUSTED


class StreamResult(NamedTuple):
    """What a consumed stream produced: the joined text and the usage record, if any.

    usage is the provider usage record carried by the stream's final chunk;
    None when the adapter reports none on its streaming path.
    """

    text: str
    usage: Optional[Usage]


def _charged(usage: Optional[Usage]) -> Optional[Usage]:
    """What a stream ended on this side was charged, for its end event.

    The last usage seen; with none, a usage with no token count, which stands for
    the reserve floor, or None when no budget is in force to charge one. Where the
    budget's hold was 0 that usage with no token count stands for a charge of 0.
    """
    if usage is None and current_cost_budget() is not None:
        return Usage()
    return usage


async def consume_model_stream(
    llm: ChatModel,
    messages: List[Message],
    *,
    events: Optional[AgentEventBus],
    source: StreamSource,
    step: Optional[int] = None,
    generation_options: Optional[Mapping[str, Any]] = None,
    reply_format: Optional[ReplyFormat] = None,
) -> StreamResult:
    """Consume llm.astream to exhaustion, emitting typed stream events, and return the result.

    generation_options are the call's options (max_tokens, temperature,
    response_schema, ...), forwarded to the adapter as keyword arguments on
    the stream.
    reply_format is the wire format the caller asked the model to write;
    the start event carries it, so a consumer picks the stream's filter
    from the event (None when the caller states none).

    When events is None the model is still consumed via astream but nothing
    is emitted. The start event fires once the first chunk has come, or when
    the first pull raises a DegradedResponse (a failed settle among them),
    which then has its DEGRADED end with a chunk_count of 0. A gate refusal, a
    BudgetExceededError, a cancellation and anything else that is not a
    DegradedResponse before the first chunk publish no stream event, since
    nothing was sent. After a start, one end event follows unless a BaseException
    other than CancelledError ends the call, or a subscriber lets any BaseException
    escape from the end event or from the start of a failed first pull. Chunk
    events carry non-empty text deltas only. The start event can fire on a usage
    chunk with no content.

    A DegradedResponse emits end(DEGRADED), discards the partial text, and
    propagates; the end event carries its usage, which is what the stream was
    charged, and None when the stream was released uncharged. Cancellation
    emits end(CANCELLED) and re-raises; any other exception emits end(ERROR)
    and propagates unwrapped. A first chunk in hand has reached this caller, so
    from there a cancel or a failure on this side closes a stream that is charged,
    and the end event carries what it was charged (ModelStreamEndEvent.usage).
    ChatModel.astream does the charging, and this reads only whether a budget is
    in force.

    When events is not None, the start and end events carry the model's
    model_name and provider, resolved from describe_config through
    resolve_model_identity, and the request digest, which equals the
    stream's ModelRequestEvent digest. A description that cannot supply the
    identity raises ConfigurationError before the model is called, the same
    refusal bind_event_bus makes. With events None nothing is resolved.

    Raises:
        ConfigurationError: When llm is not a ChatModel.
    """
    checked_chat_model(llm, "consume_model_stream")
    options: Dict[str, Any] = dict(generation_options or {})
    stream_id = next(_STREAM_IDS)
    identity: Dict[str, Any] = {}
    if events is not None:
        model_name, provider = resolve_model_identity(lambda: llm.describe_config())
        identity = {
            "model_name": model_name,
            "provider": provider,
            "request_digest": request_digest(messages),
        }
    start_event = functools.partial(
        ModelStreamStartEvent, reply_format=reply_format, **identity
    )
    end_event = functools.partial(ModelStreamEndEvent, **identity)

    def _emit(event: FairlibEvent) -> None:
        if events is not None:
            events.emit(event)

    first_chunk: Message | _StreamEnd
    try:
        iterator = llm.astream(messages, **options)
        try:
            first_chunk = await iterator.__anext__()
        except StopAsyncIteration:
            first_chunk = _STREAM_EXHAUSTED
    except DegradedResponse as exc:
        _emit(start_event(stream_id=stream_id, source=source, step=step))
        _emit(
            end_event(
                stream_id=stream_id,
                source=source,
                finish_reason=StreamFinishReason.DEGRADED,
                chunk_count=0,
                total_chars=0,
                step=step,
                usage=failure_usage(exc),
            )
        )
        raise

    parts: List[str] = []
    chunk_count = 0
    usage = reply_usage(first_chunk)
    # An Exception out of the stream's own pull, a DegradedResponse apart, was
    # released, so its end carries None.
    pulling = False
    try:
        try:
            _emit(start_event(stream_id=stream_id, source=source, step=step))
            chunk = first_chunk
            while chunk is not _STREAM_EXHAUSTED:
                content = chunk.text
                # Usage rides on content-less partial chunks and on the
                # final chunk; each is cumulative, so the last one seen is
                # the stream's count so far and the final one its record.
                chunk_usage = reply_usage(chunk)
                if chunk_usage is not None:
                    usage = chunk_usage
                if content:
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
                    _emit(event)
                pulling = True
                try:
                    chunk = await iterator.__anext__()
                except StopAsyncIteration:
                    chunk = _STREAM_EXHAUSTED
                pulling = False
        finally:
            # Close the generator so adapter cleanup runs when a consumer-side
            # failure abandons it between yields; a close error never masks
            # the propagating cause, and a cancellation during the close reaches
            # the caller.
            try:
                await iterator.aclose()
            except Exception:  # noqa: BLE001 - close is best-effort
                pass
    except asyncio.CancelledError:
        _emit(
            end_event(
                stream_id=stream_id,
                source=source,
                finish_reason=StreamFinishReason.CANCELLED,
                chunk_count=chunk_count,
                total_chars=0,
                step=step,
                usage=_charged(usage),
            )
        )
        raise
    except DegradedResponse as exc:
        _emit(
            end_event(
                stream_id=stream_id,
                source=source,
                finish_reason=StreamFinishReason.DEGRADED,
                chunk_count=chunk_count,
                total_chars=0,
                step=step,
                usage=failure_usage(exc),
            )
        )
        raise
    except Exception:
        _emit(
            end_event(
                stream_id=stream_id,
                source=source,
                finish_reason=StreamFinishReason.ERROR,
                chunk_count=chunk_count,
                total_chars=0,
                step=step,
                usage=None if pulling else _charged(usage),
            )
        )
        raise

    text = "".join(parts)
    _emit(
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
    return StreamResult(text, usage)
