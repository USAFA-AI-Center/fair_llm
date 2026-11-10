# <NOT_REVIEWED>
# fairlib/core/interfaces/tool_source.py
"""The contract of a tool source: a collection of tools a registry reads per step."""

from abc import ABC, abstractmethod
from typing import Sequence

from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.types import ToolSourceContext


class ToolSource(ABC):
    """A collection of tools an adopter writes and passes to ToolRegistry.add_source.

    id names the source in refusals and is unique within a registry. MCP
    servers, tool search and per-step filtering are all sources. Names are
    unique within a source, and a tool listed for a step is the same object
    every time that step asks. A name another source or a registered tool
    holds is refused, typed, at the read that first shows it. A failure of a
    source raises a FairlibError, which propagates; any other exception is
    refused as a ConfigurationError naming the source. fairlib does the
    opening, reading and closing, so a source names no registry method.
    """

    id: str

    @abstractmethod
    async def tools(self, context: ToolSourceContext) -> Sequence[AbstractTool]:
        """Return the tools this source offers for context.step.

        The answer may differ between steps. It is read at the start of each
        run and before each step's planner call, and possibly more than once
        for one step, so it counts nothing per read. Each tool is held to what
        ToolRegistry.register_tool asks.
        """
        ...

    async def open(self, context: ToolSourceContext) -> None:
        """Take what the source holds for its runs, such as a connection; the default does nothing.

        Awaited before the source is first read for a run. It may be awaited
        once for several overlapping runs, with the context of any one of them,
        so it takes nothing per run, and it may be awaited again for a later
        run. An open that raises releases what it took, and no close follows.
        """
        return None

    async def close(self) -> None:
        """Release what open took; the default does nothing.

        Awaited after the last overlapping run ends, on every path, an error
        included. A failure here is logged and leaves the run's outcome as it
        is, so a source does not rely on one being seen.
        """
        return None
