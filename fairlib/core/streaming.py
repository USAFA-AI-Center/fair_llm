# fairlib.core.streaming.py
"""
Shared consumption of a streaming model call into typed bus events.

consume_model_stream is the single implementation behind every streaming
model call in the framework: the planner's turn completion and the
agent's validator-rewrite call both delegate here, so the event contract
(one start, contiguous chunk deltas, exactly one end per start) is
written once. It lives in core because it depends only on the model and
event-bus interfaces plus the core event types, and both the planning
and agent modules consume it.

consume_model_stream is a module function rather than a class: it is a
stateless transform over one model call with no state or polymorphism
to earn a class.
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

# Process-wide monotonic stream ids. next() on itertools.count is atomic
# under CPython, so concurrent agents sharing the process never collide.
_STREAM_IDS = itertools.count(1)

# Loop sentinel distinct from every possible yielded value, so an adapter
# that (incorrectly) yields None cannot end the stream early.
_STREAM_EXHAUSTED = object()


async def consume_model_stream(
    llm: AbstractChatModel,
    messages: List[Message],
    *,
    events: Optional[AbstractEventBus],
    source: StreamSource,
    step: Optional[int] = None,
) -> str:
    """Consume llm.astream to exhaustion, emitting typed stream events.

    Returns the accumulated response text, which the caller hands to the
    same parse or return path the non-streaming ainvoke call feeds. When
    events is None the model is still consumed via astream but nothing
    is emitted.

    Event contract:
    - The start event is emitted only after the first chunk attempt
      resolves whether the adapter streams natively; a call that fails
      before its first chunk emits nothing (the stream never opened).
      The one exception is the simulated replay: NotImplementedError
      commits the call to streaming mode, so the start precedes the
      replay invocation and a replay failure still closes the stream.
      After a start, exactly one end event follows on every path.
    - Chunk events carry non-empty text deltas only; empty or non-text
      chunk contents are skipped without consuming a chunk_index.
    - An adapter that does not stream (NotImplementedError before the
      first chunk) is replayed via ainvoke as a single chunk with
      simulated=True on start and end. A NotImplementedError raised
      AFTER the first chunk propagates instead - falling back there
      would invoke the model twice. An adapter that buffers internally
      and yields one full chunk (the load balancer) reports
      simulated=False: the caller cannot see through the adapter, by
      the same agnosticism rule that keeps provider types inside the
      MAL. A non-text response on the replay path accumulates as ""
      and the caller's normal empty-content handling applies.
    - Mid-stream DegradedResponse: end(DEGRADED) is emitted, the partial
      accumulation is DISCARDED (parsing a truncated body would
      manufacture parse errors that mask the real degradation), and the
      typed error propagates.
    - Cancellation: end(CANCELLED) is emitted and CancelledError
      re-raised immediately - never swallowed.
    - Any other exception: end(ERROR) is emitted and the exception
      propagates unwrapped, so a start is never left dangling.
    """
    stream_id = next(_STREAM_IDS)

    def _emit(event: FairlibEvent) -> None:
        if events is not None:
            events.emit(event)

    try:
        iterator = llm.astream(messages)
        first_chunk: Optional[Message] = await iterator.__anext__()
    except NotImplementedError:
        # The adapter cannot stream, so the call is committed to the
        # simulated mode: the start event precedes the replay invocation
        # and a replay failure still closes the stream with an end event.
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
                # A yielded None (or any shape without a content
                # attribute) is a malformed adapter chunk and raises a
                # typed AdapterError, closing the stream with end(ERROR)
                # - it must not silently truncate the response. A
                # conforming chunk whose content is empty or not text is
                # skipped without consuming a chunk_index.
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
                    # Counted before the emit so the end event's
                    # chunk_count stays accurate even if a misbehaving
                    # subscriber lets a BaseException escape the bus
                    # mid-delivery.
                    chunk_count += 1
                    _emit(event)
                try:
                    chunk = await iterator.__anext__()
                except StopAsyncIteration:
                    chunk = _STREAM_EXHAUSTED
        finally:
            # Consumer-side failures (a malformed chunk, a misbehaving
            # subscriber) abandon the generator between yields; close it
            # so adapter cleanup (e.g. a background generation thread's
            # streamer) runs. On exhaustion this is a no-op. Errors from
            # the close itself never mask the propagating cause.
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
