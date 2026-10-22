# <NOT_REVIEWED>
"""
The contract for incremental filters over a model token stream.

A stream filter turns the raw deltas of one model stream (the text carried
by ModelStreamChunkEvent, or any equivalent delta source) into the
consumer-facing portion of that stream: typically the final-answer text,
with planner scaffolding held back. It is a pure incremental transformer,
not an event-bus subscriber; a consumer calls feed and finish directly, and
a bus-driven consumer wraps one in a subscriber callback. Concrete filters
encode one planner wire format and live in the planning module. One filter
instance serves exactly one stream and is not reusable across streams.
"""

import abc


class AbstractStreamFilter(abc.ABC):
    """Incremental transformer from raw stream deltas to answer text."""

    @abc.abstractmethod
    def feed(self, delta: str) -> str:
        """Consume one raw delta; return newly confirmed output text.

        Returns the empty string while the filter is still withholding
        text (scaffolding, or a marker that may continue in the next
        delta). Output across all feed calls plus the final finish call
        concatenates to the filtered stream.
        """
        ...

    @abc.abstractmethod
    def finish(self) -> str:
        """Signal end-of-stream; return any withheld tail text.

        Called exactly once, after the last delta. A filter holding a
        partial line that the end of stream resolves (no trailing newline)
        releases it here.
        """
        ...
