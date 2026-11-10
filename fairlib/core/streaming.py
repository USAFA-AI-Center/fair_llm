# <NOT_REVIEWED>
# fairlib/core/streaming.py
"""Consume a streaming model call into typed bus events.

consume_model_stream is the one implementation behind every streaming model
call (planner turns and the validator rewrite), so the event contract its
docstring states, a start, contiguous chunk deltas, the answer text a stream
filter confirms and an end, is written once.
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

from fairlib.core.chat_model import ChatModel, checked_chat_model
from fairlib.core.errors import ConfigurationError, DegradedResponse, FairlibError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    FairlibEvent,
    ModelStreamAnswerEvent,
    ModelStreamChunkEvent,
    ModelStreamEndEvent,
    ModelStreamStartEvent,
    StreamFinishReason,
    StreamSource,
)
from fairlib.core.interfaces.streaming import AbstractStreamFilter
from fairlib.core.limits import (
    checked,
    exact_isinstance,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.message import Message, Usage
from fairlib.core.model_invocation import (
    reply_usage,
    request_digest,
    resolve_model_identity,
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

    usage is the provider usage record carried by the stream's final chunk;
    None when the adapter reports none on its streaming path.
    """

    text: str
    usage: Optional[Usage]


def _confirmed(stream_filter: AbstractStreamFilter, delta: Optional[str]) -> str:
    """The text one feed of delta, or the finish when delta is None, confirmed.

    The filter is adopter code: an exception that is not a fairlib error, a
    DegradedResponse (a filter reads the reply, it cannot degrade it), or a
    result that is not a str, is refused with ConfigurationError naming the
    member. A coroutine returned is closed before the refusal.
    """
    member = "finish" if delta is None else "feed"
    name = f"{type_name(stream_filter)}.{member}"
    try:
        text = stream_filter.finish() if delta is None else stream_filter.feed(delta)
    except Exception as exc:  # noqa: BLE001 - a stream filter is adopter code
        if exact_isinstance(exc, FairlibError) and not exact_isinstance(
            exc, DegradedResponse
        ):
            raise
        raise ConfigurationError(
            f"{name} raised {exception_type_name(exc)}: {exception_text(exc)}"
        ) from exc
    if not exact_isinstance(text, str):
        if asyncio.iscoroutine(text):
            text.close()
        raise ConfigurationError(
            f"{name} returned {type_name(text)}, not the answer text it confirmed."
        )
    return text


async def consume_model_stream(
    llm: ChatModel,
    messages: List[Message],
    *,
    events: Optional[AgentEventBus],
    source: StreamSource,
    step: Optional[int] = None,
    generation_options: Optional[Mapping[str, Any]] = None,
    stream_filter: Optional[AbstractStreamFilter] = None,
) -> StreamResult:
    """Consume llm.astream to exhaustion, emitting typed stream events, and return the result.

    generation_options are the call's options (max_tokens, temperature,
    response_schema, ...), forwarded to the adapter as keyword arguments on
    the stream.
    stream_filter is the filter the planner supplies for this call
    (AbstractPlanner.stream_filter), or None. Each chunk's text is fed to it,
    and each non-empty text it confirms is published as a
    ModelStreamAnswerEvent right after that chunk's event; on a COMPLETED
    stream its finish tail is published before the end event. A stream that
    ends any other way is never finished. A filter that raises an exception
    that is not a fairlib error, raises a DegradedResponse, or returns
    anything but a str, is refused with ConfigurationError and the stream
    ends ERROR. The returned text is the raw reply either way.

    When events is None the model is still consumed via astream but nothing
    is emitted and no filter is fed. The start event fires once the first
    chunk has come, or when the first pull raises a DegradedResponse (a failed
    settle among them), which then has its DEGRADED end with a chunk_count of
    0. A gate refusal, a
    BudgetExceededError, a cancellation and anything else that is not a
    DegradedResponse before the first chunk publish no stream event, since
    nothing was sent. After a start, one end event follows unless a BaseException
    other than CancelledError ends the call, or a subscriber lets any BaseException
    escape from the end event or from the start of a failed first pull. Chunk
    events carry non-empty text deltas only. The start event can fire on a usage
    chunk with no content.

    A DegradedResponse emits end(DEGRADED), discards the partial text, and
    propagates. Cancellation emits end(CANCELLED) and re-raises; any other
    exception emits end(ERROR) and propagates unwrapped. A first chunk in hand
    has reached this caller, so from there the stream is charged however it
    ends. ChatModel.astream does the charging and publishes the call's one
    ModelInvocationEvent on the model's bound buses, which states what it was
    charged; this publishes no accounting of its own.

    When events is not None, the start and end events carry the model's
    model_name and provider, resolved from describe_config through
    resolve_model_identity, and the request digest, which equals the
    stream's ModelRequestEvent digest. A description that cannot supply the
    identity raises ConfigurationError before the model is called, the same
    refusal bind_event_bus makes. With events None nothing is resolved.

    Raises:
        ConfigurationError: When llm is not a ChatModel, or stream_filter is
            neither None nor an AbstractStreamFilter, before the model is
            called.
    """
    checked_chat_model(llm, "consume_model_stream")
    if stream_filter is not None:
        owner = "consume_model_stream stream_filter"
        checked(stream_filter, AbstractStreamFilter, owner, " None is accepted.")
    answer_filter = stream_filter if events is not None else None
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
    start_event = functools.partial(ModelStreamStartEvent, **identity)
    end_event = functools.partial(ModelStreamEndEvent, **identity)

    def _emit(event: FairlibEvent) -> None:
        if events is not None:
            events.emit(event)

    def _answer(text: str) -> None:
        if text:
            _emit(
                ModelStreamAnswerEvent(
                    stream_id=stream_id, source=source, text=text, step=step
                )
            )

    first_chunk: Message | _StreamEnd
    try:
        iterator = llm.astream(messages, **options)
        try:
            first_chunk = await iterator.__anext__()
        except StopAsyncIteration:
            first_chunk = _STREAM_EXHAUSTED
    except DegradedResponse:
        _emit(start_event(stream_id=stream_id, source=source, step=step))
        _emit(
            end_event(
                stream_id=stream_id,
                source=source,
                finish_reason=StreamFinishReason.DEGRADED,
                chunk_count=0,
                total_chars=0,
                step=step,
            )
        )
        raise

    parts: List[str] = []
    chunk_count = 0
    usage = reply_usage(first_chunk)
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
                    if answer_filter is not None:
                        _answer(_confirmed(answer_filter, content))
                try:
                    chunk = await iterator.__anext__()
                except StopAsyncIteration:
                    chunk = _STREAM_EXHAUSTED
            if answer_filter is not None:
                _answer(_confirmed(answer_filter, None))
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
            )
        )
        raise
    except DegradedResponse:
        _emit(
            end_event(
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
        _emit(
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
    _emit(
        end_event(
            stream_id=stream_id,
            source=source,
            finish_reason=StreamFinishReason.COMPLETED,
            chunk_count=chunk_count,
            total_chars=len(text),
            step=step,
        )
    )
    return StreamResult(text, usage)
