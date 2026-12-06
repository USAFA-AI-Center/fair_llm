# fairlib/modules/action/tools/memory_tools.py
"""The tools an agent remembers and recalls through, over any long-term memory."""

from typing import Optional

from pydantic import BaseModel, Field

from fairlib.core.errors import ToolInvocationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.long_term_memory import AbstractLongTermMemory
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.limits import checked
from fairlib.core.message import Message
from fairlib.core.types import (
    SideEffect,
    Taint,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.memory.long_term import recalled_text


class RememberInput(BaseModel):
    """The fact to keep for later sessions."""

    text: str = Field(
        description="One fact to remember, stated so it reads on its own later."
    )


class RecallInput(BaseModel):
    """What to look up among the facts kept earlier."""

    query: str = Field(description="What to look up among the facts remembered.")


class RememberTool(AbstractTool):
    """Keeps a fact in a long-term memory, stamped with the run that kept it.

    The message carries the call's run_id and the run's taint as metadata.
    The taint is clean, unknown or untrusted, and unknown counts as tainted.
    A call of memory.forget({"run_id": ...}) removes what one run kept. A
    call of forget({"taint": "untrusted"}) removes what every untrusted run
    kept. It is MUTATING: an authorizer that refuses mutating calls in a
    tainted run refuses it once anything untrusted, a recall included, has
    reached the run.
    """

    name = "remember"
    description = "Keep one fact in long-term memory, so a later session can recall it."
    input_schema = RememberInput
    output_schema = TextResult
    side_effect = SideEffect.MUTATING
    # Its result is a fixed confirmation.
    output_taint = Taint.CLEAN

    def __init__(self, memory: AbstractLongTermMemory) -> None:
        self._memory = checked(memory, AbstractLongTermMemory, "RememberTool")

    def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
        self._memory.bind_event_bus(events)

    async def acall(
        self, tool_input: RememberInput, context: ToolCallContext
    ) -> ToolOutput:
        stamp = {"run_id": context.run_id, "taint": context.taint}
        try:
            await self._memory.remember(Message.user(tool_input.text, metadata=stamp))
        except Exception as exc:
            raise ToolInvocationError.wrap(self.name, exc) from exc
        return TextResult(result="Remembered.")


class RecallTool(AbstractTool):
    """Looks up the facts a long-term memory kept, nearest the query first.

    It lists them as RecallContextProvider does, each bounded and cleaned as
    untrusted text.
    """

    name = "recall"
    description = "Look up facts remembered in earlier sessions."
    input_schema = RecallInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self, memory: AbstractLongTermMemory, top_k: int = 3) -> None:
        self._memory = checked(memory, AbstractLongTermMemory, "RecallTool")
        self._top_k = checked(top_k, int, "RecallTool's top_k")

    def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
        self._memory.bind_event_bus(events)

    async def acall(
        self, tool_input: RecallInput, context: ToolCallContext
    ) -> ToolOutput:
        try:
            recalled = await self._memory.recall(tool_input.query, self._top_k)
        except Exception as exc:
            raise ToolInvocationError.wrap(self.name, exc) from exc
        if not recalled:
            return TextResult(result="Nothing was recalled for this query.")
        return TextResult(result=recalled_text(recalled))
