# <NOT_REVIEWED>
"""
A flaky tool is retried by the agent, not by your code.

Overview:
    An order-status tool reads a local order database that is busy: its first
    two calls raise a ToolInvocationError of kind TIMEOUT, and the third
    answers, so every run fails the same way. The agent is built with
    max_tool_retries=2. It re-dispatches the failed call itself, after the
    back-off the tool suggests, emits a ToolCallRetryEvent before each retry,
    and the model reads only the result of the call that succeeded. The
    application writes no retry loop.

Teaches:
    - SimpleAgent(max_tool_retries=2): the agent's re-dispatch budget for a
        retryable failure of a READ_ONLY or EXTERNAL_READ tool, within one
        turn
    - ToolInvocationError(kind=TIMEOUT, retry_after=...): a tool's typed
        failure; the kind makes it retryable, and retry_after is the back-off
        the agent waits
    - ToolCallRetryEvent: one per re-dispatch, with its attempt number, the
        budget and the back-off
    - ToolCallPostEvent: the outcome of every attempt, failed or succeeded

You will see:
    The tool's three attempts (two timeouts, then the order's status), a
    retry line before each re-dispatch, and the model's final answer built
    from the status.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/reliability/demo_tool_retry.py
"""

import asyncio
import os

from pydantic import BaseModel, Field

from fairlib import (
    AbstractTool,
    ChatModel,
    HuggingFaceAdapter,
    ReActPlanner,
    SideEffect,
    SimpleAgent,
    TextResult,
    ToolCallContext,
    ToolCallPostEvent,
    ToolCallRetryEvent,
    ToolExecutor,
    ToolInvocationError,
    ToolOutput,
    ToolRegistry,
    WorkingMemory,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")
BUSY_CALLS = 2


class OrderStatusInput(BaseModel):
    order_id: str = Field(..., description="The order number, such as 1042.")


class OrderStatusTool(AbstractTool):
    """Reads an order's status from a database that is busy for its first calls."""

    name = "order_status"
    description = "Look up the shipping status of one order by its order number."
    input_schema = OrderStatusInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self) -> None:
        self.calls = 0

    async def acall(
        self, tool_input: OrderStatusInput, context: ToolCallContext
    ) -> ToolOutput:
        self.calls += 1
        if self.calls <= BUSY_CALLS:
            raise ToolInvocationError(
                f"The order database was busy and did not answer within 1 s "
                f"(call {self.calls}).",
                tool_name=self.name,
                kind=ToolInvocationError.Kind.TIMEOUT,
                retry_after=0.5,
            )
        return TextResult(
            result=f"Order {tool_input.order_id}: shipped 2026-10-28 by ground, "
            "arriving 2026-10-31."
        )


def show_attempt(event: ToolCallPostEvent) -> None:
    """Print the outcome of one dispatch of a tool, the first or a retry."""
    if event.succeeded:
        print(f"  [attempt] {event.tool_name} answered: {event.observation}")
    else:
        print(f"  [attempt] {event.tool_name} failed: {event.error}")


def show_retry(event: ToolCallRetryEvent) -> None:
    """Print the agent's decision to re-dispatch a failed call."""
    print(
        f"  [retry] {event.tool_name} {event.tool_input}: retry "
        f"{event.retry_attempt} of {event.max_tool_retries}, "
        f"after {event.retry_after} s"
    )


async def main() -> None:
    print(f"Loading {MODEL_NAME}...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )
    registry = ToolRegistry()
    registry.register_tool(OrderStatusTool())
    agent = SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        max_steps=4,
        max_tool_retries=2,
    )
    agent.events.subscribe(ToolCallPostEvent, show_attempt)
    agent.events.subscribe(ToolCallRetryEvent, show_retry)

    question = "Where is my order 1042, and when will it arrive?"
    print(f"\nYou: {question}")
    answer = await agent.arun(question)
    print(f"\nAgent: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
