# <NOT_REVIEWED>
# fairlib/core/interfaces/streaming.py
"""
The contract for incremental filters over a model token stream.

A stream filter turns the raw deltas of one model stream into the answer
text the stream carries, with the rest of the reply held back. It is a pure
incremental transformer, not an event-bus subscriber: a planner supplies one
for its streamed calls (AbstractPlanner.stream_filter), consume_model_stream
feeds it the stream's deltas and publishes what it confirms as
ModelStreamAnswerEvent, and a consumer reads those events.
"""

import abc


class AbstractStreamFilter(abc.ABC):
    """Incremental transformer from raw stream deltas to answer text.

    A filter is paired with the planner that supplies it: fed any split of a
    reply that planner's model wrote, then finished, its outputs join to the
    final answer text the planner reads from that reply, and to nothing for
    a reply that holds none. One instance serves exactly one stream. Once
    finished it is spent: a later feed or finish raises ConfigurationError.
    Neither member does I/O or emits an event.
    """

    @abc.abstractmethod
    def feed(self, delta: str) -> str:
        """Consume one raw delta; return newly confirmed answer text.

        Returns the empty string while the filter is still withholding
        text (the rest of the reply, or a marker that may continue in the
        next delta), and for an empty delta. Raises ConfigurationError once
        the filter has finished.
        """
        ...

    @abc.abstractmethod
    def finish(self) -> str:
        """Signal end-of-stream; return any withheld answer text.

        Called once, after the last delta of a stream that completed. A
        filter holding a partial line that the end of stream resolves (no
        trailing newline) releases it here. Raises ConfigurationError when
        called a second time.
        """
        ...
