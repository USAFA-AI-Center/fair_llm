# demo_lifecycle_hooks.py

"""
Lifecycle hooks in the SimpleAgent ReAct loop (issue #74).

Unlike the event bus (observe-only), lifecycle hooks can intercept,
modify, or veto actions at pre-model, pre-tool, and post-tool points.
This demo is model-free: a mock planner and executor exercise block
and modify hooks while printing LifecycleHookEvent ticker lines.

Run:
    python demos/demo_lifecycle_hooks.py
"""

import asyncio
from typing import List
from unittest.mock import AsyncMock, MagicMock

from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import LifecycleHookEvent
from fairlib.core.interfaces.executor import AbstractToolExecutor
from fairlib.core.interfaces.lifecycle_hooks import (
    CallableLifecycleHooks,
    HookResult,
    PostToolHookContext,
    PreToolHookContext,
)
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import Action, FinalAnswer, Message, Thought
from fairlib.modules.agent.simple_agent import SimpleAgent


async def block_dangerous_tool(ctx: PreToolHookContext) -> HookResult:
  if ctx.tool_name == "dangerous_tool":
    return HookResult.veto("security policy blocked this tool")
  return HookResult.proceed_default()


async def audit_observation(ctx: PostToolHookContext) -> HookResult:
  return HookResult.modify_observation(
    f"[audited] {ctx.observation}",
    reason="append audit label",
  )


def _on_hook(event: LifecycleHookEvent) -> None:
  print(
    f"[hook] step={event.step} point={event.hook_point.value} "
    f"action={event.action.value} tool={event.tool_name!r} "
    f"reason={event.reason!r}"
  )


async def main() -> None:
  bus = AgentEventBus()
  bus.subscribe(LifecycleHookEvent, _on_hook)

  memory = MagicMock()
  memory.aget_history = AsyncMock(return_value=[])
  memory.add_message = MagicMock()

  planner = MagicMock(spec=AbstractPlanner)
  thought = Thought(text="try blocked tool then safe tool")
  blocked = Action(tool_name="dangerous_tool", tool_input={"x": 1})
  safe = Action(tool_name="safe_tool", tool_input={"y": 2})
  planner.aplan = AsyncMock(
    side_effect=[
      (thought, blocked),
      (thought, safe),
      FinalAnswer(text="done"),
    ]
  )
  planner.format_turn_for_memory = MagicMock(
    return_value=Message(role="assistant", content="turn")
  )
  planner.format_observation_for_memory = MagicMock(
    side_effect=lambda tool_name, observation, call_id=None: Message(
      role="tool", content=observation
    )
  )

  executor = MagicMock(spec=AbstractToolExecutor)
  executor.aexecute = AsyncMock(return_value="raw result")

  hooks = CallableLifecycleHooks(
    pre_tool=block_dangerous_tool,
    post_tool=audit_observation,
  )

  agent = SimpleAgent(
    llm=MagicMock(spec=AbstractChatModel),
    planner=planner,
    tool_executor=executor,
    memory=memory,
    events=bus,
    lifecycle_hooks=hooks,
  )

  answer = await agent.arun("go")
  print(f"Agent: {answer}")
  tool_observations: List[str] = [
    call.args[0].content
    for call in memory.add_message.call_args_list
    if isinstance(call.args[0], Message) and call.args[0].role == "tool"
  ]
  print("Committed observations:")
  for obs in tool_observations:
    print(f"  - {obs}")
  assert executor.aexecute.await_count == 1
  assert any("security policy blocked" in obs for obs in tool_observations)
  assert any(obs.startswith("[audited] raw result") for obs in tool_observations)
  print("Lifecycle hooks demo complete.")


if __name__ == "__main__":
  asyncio.run(main())
