# <NOT_REVIEWED>
# tests/dispatching.py
"""Direct dispatches for tests that drive a ToolExecutor with no agent: one run per dispatch."""

from typing import Any, List, Sequence

from fairlib.core.message import Action
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.types import ToolCallResult


async def dispatch_one(
    executor: ToolExecutor, tool_name: str, tool_input: object
) -> str:
    """Run one call through aexecute in a run of its own."""
    async with executor.run():
        return await executor.aexecute(tool_name, tool_input)


async def dispatch_batch(
    executor: ToolExecutor, calls: Sequence[Action], **kwargs: Any
) -> List[ToolCallResult]:
    """Run one batch through aexecute_batch in a run of its own."""
    async with executor.run():
        return await executor.aexecute_batch(calls, **kwargs)
