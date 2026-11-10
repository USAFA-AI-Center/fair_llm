# <NOT_REVIEWED>
# tests/tool_context.py
"""A context for a test that calls a tool directly, built as an adopter's test builds it."""

from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.managed_workspace import ManagedWorkspace
from fairlib.core.types import Taint, ToolCallContext


def call_context(
    tool: AbstractTool, run_id: str = "t", call_id: str = "c"
) -> ToolCallContext:
    """The context a direct call of tool passes; its workspace holds no backend, no manager and an unknown taint."""
    return ToolCallContext(
        run_id,
        call_id,
        ManagedWorkspace(None, tool),
        None,
        Taint.UNKNOWN,
        (),
        None,
    )
