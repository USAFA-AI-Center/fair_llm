"""Consume a streaming model call into typed bus events.

consume_model_stream is the one implementation behind every streaming model
call (planner turns and the validator rewrite), so the event contract of one
start, contiguous chunk deltas, and exactly one end is written once.
"""

import asyncio
import itertools
from typing import List, Optional

from fairlib.core.errors import AdapterError, DegradedResponse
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
from fairlib.core.message import Message

# Process-wide monotonic stream ids; next() on itertools.count is atomic under CPython.
_STREAM_IDS = itertools.count(1)

# Loop sentinel distinct from any yielded value, so a yielded None cannot end the stream early.
_STREAM_EXHAUSTED = object()


async def consume_model_stream(
    llm: AbstractChatModel,
    messages: List[Message],
    *,
    events: Optional[AbstractEventBus],
    source: StreamSource,
    step: Optional[int] = None,
) -> str:
    """Consume llm.astream to exhaustion, emitting typed stream events, and return the text.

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
    """
    stream_id = next(_STREAM_IDS)

    def _emit(event: FairlibEvent) -> None:
        if events is not None:
            events.emit(event)

    try:
        iterator = llm.astream(messages)
        first_chunk: Optional[Message] = await iterator.__anext__()
    except NotImplementedError:
        # Simulated mode: the start precedes the replay call so a replay
        # failure still closes the stream with an end event.
        _emit(
            ModelStreamStartEvent(
                stream_id=stream_id, source=source, step=step, simulated=True
            )
        )
        try:
            response = await llm.ainvoke(messages)
        except asyncio.CancelledError:
            _emit(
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
            _emit(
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
            _emit(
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
        chunk_count = 0
        if text:
            _emit(
                ModelStreamChunkEvent(
                    stream_id=stream_id,
                    source=source,
                    text=text,
                    chunk_index=0,
                    step=step,
                )
            )
            chunk_count = 1
        _emit(
            ModelStreamEndEvent(
                stream_id=stream_id,
                source=source,
                finish_reason=StreamFinishReason.COMPLETED,
                chunk_count=chunk_count,
                total_chars=len(text),
                step=step,
                simulated=True,
            )
        )
        return text
    except StopAsyncIteration:
        first_chunk = _STREAM_EXHAUSTED

    _emit(ModelStreamStartEvent(stream_id=stream_id, source=source, step=step))

    parts: List[str] = []
    chunk_count = 0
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
                    _emit(event)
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
        _emit(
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
        _emit(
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
        _emit(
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
    _emit(
        ModelStreamEndEvent(
            stream_id=stream_id,
            source=source,
            finish_reason=StreamFinishReason.COMPLETED,
            chunk_count=chunk_count,
            total_chars=len(text),
            step=step,
        )
    )
    return text
