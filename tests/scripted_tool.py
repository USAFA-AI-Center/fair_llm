# tests/scripted_tool.py
"""A real AbstractTool that plays scripted replies, for tests that run a real ToolExecutor."""

from __future__ import annotations

import inspect
from typing import Any, Callable, List, Type, Union

from pydantic import BaseModel

from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.types import (
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)

ToolReply = Union[str, ToolOutput, BaseException, Callable[[Any], Any]]


class ScriptedTool(AbstractTool):
    """Answers each call from its replies in order, and the last reply repeats.

    A str reply returns a TextResult holding it. A ToolOutput is returned as it is.
    An exception is raised. A callable is called with the validated input, sync or
    async, and its result is read the same way. With no replies the tool echoes
    its input text. inputs holds each validated input the tool received.
    """

    def __init__(
        self,
        name: str,
        *replies: ToolReply,
        side_effect: SideEffect = SideEffect.READ_ONLY,
        input_schema: Type[BaseModel] = StringInput,
        output_schema: Type[ToolOutput] = TextResult,
        description: str = "",
    ) -> None:
        self.name = name
        self.description = description or f"Scripted test tool {name}."
        self.side_effect = side_effect
        self.input_schema = input_schema
        self.output_schema = output_schema
        self.replies = replies
        self.inputs: List[Any] = []

    async def acall(self, tool_input: Any, context: ToolCallContext) -> ToolOutput:
        self.inputs.append(tool_input)
        if not self.replies:
            return TextResult(result=str(getattr(tool_input, "input", tool_input)))
        reply: Any = self.replies[min(len(self.inputs), len(self.replies)) - 1]
        if callable(reply) and not isinstance(reply, BaseException):
            reply = reply(tool_input)
            if inspect.isawaitable(reply):
                reply = await reply
        if isinstance(reply, BaseException):
            raise reply
        return TextResult(result=reply) if isinstance(reply, str) else reply
