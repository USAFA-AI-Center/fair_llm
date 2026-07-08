"""
Demo of post-action verification in the SimpleAgent ReAct loop.

Issue #73 closes the gather -> act -> verify -> repeat gap: after a tool
dispatches successfully, an optional action verifier can run deterministic
checks (rules, linters, tests, tool probes) and feed structured feedback
back into the loop as an augmented observation.

This demo is model-free. A mock planner and executor stand in for the LLM
and tools so you can watch verification reject a non-numeric observation,
append corrective feedback to memory, and let the next planner step recover.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

from fairlib import (
    ActionVerificationEvent,
    FinalAnswer,
    Message,
    SimpleAgent,
    Thought,
    VerificationContext,
    VerificationResult,
)
from fairlib.core.interfaces.executor import AbstractToolExecutor
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import Action


async def require_numeric_observation(ctx: VerificationContext) -> VerificationResult:
    if any(ch.isdigit() for ch in ctx.observation):
        return VerificationResult.approve()
    return VerificationResult.reject(
        "Calculator output must include at least one digit."
    )


def _on_verification(event: ActionVerificationEvent) -> None:
    status = "passed" if event.passed else f"failed ({event.feedback})"
    print(f"  [verify] tool={event.tool_name!r} step={event.step} {status}")


async def main() -> None:
    memory = MagicMock()
    memory.aget_history = AsyncMock(return_value=[])
    committed: list[str] = []

    def record_message(msg: Message) -> None:
        committed.append(msg.content)

    memory.add_message = MagicMock(side_effect=record_message)

    planner = MagicMock(spec=AbstractPlanner)
    executor = MagicMock(spec=AbstractToolExecutor)
    executor.event_bus = None

    thought = Thought(text="Use the calculator.")
    action = Action(tool_name="calc", tool_input={"expr": "1+1"})
    planner.aplan = AsyncMock(
        side_effect=[
            (thought, action),
            FinalAnswer(text="The answer is ready."),
        ]
    )
    planner.format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="assistant turn")
    )
    planner.format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="tool", content=observation
        )
    )
    executor.aexecute = AsyncMock(return_value="words without digits")

    agent = SimpleAgent(
        llm=MagicMock(spec=AbstractChatModel),
        planner=planner,
        tool_executor=executor,
        memory=memory,
        action_verifier=require_numeric_observation,
    )
    agent.events.subscribe(ActionVerificationEvent, _on_verification)

    print("Running gather -> act -> verify demo...")
    answer = await agent.arun("What is 1+1?")
    print(f"Final answer: {answer!r}")
    print("Committed observations:")
    for line in committed:
        if "Verification failed" in line or "words without digits" in line:
            print(f"  - {line}")
    print("Post-action verification demo complete.")


if __name__ == "__main__":
    asyncio.run(main())
