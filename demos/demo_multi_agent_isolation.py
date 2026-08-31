# demo_multi_agent_isolation.py
"""
Multi-agent isolation (#65) + capability attenuation (#47).

Deterministic security demo (no live model download): a WorkerAgentTool
wraps echo workers under a parent capability bag. Shows:

  - Fresh memory each delegation (prior history does not leak)
  - Provenance-tagged WorkerSummaryResult (not a transcript)
  - Communicator handoff of the summary only
  - Child bag cannot widen parent grants; ungranted tools are denied

This is an isolation/capability teaching demo, not an end-to-end LLM run.

Run:
    python demos/demo_multi_agent_isolation.py
"""

from __future__ import annotations

import asyncio
import sys

from fairlib.core.base_agent import BaseAgent
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import CapabilityAttenuationError, ToolInvocationError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
)
from fairlib.core.message import Message
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.worker_tool import (
    WORKER_SUMMARY_MARKER_KEY,
    WorkerAgentTool,
    WorkerSubtaskInput,
)
from fairlib.modules.communication.in_memory_communicator import InMemoryCommunicator
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.security.basic_security_manager import BasicSecurityManager


class _AllowedTool(AbstractTool):
    name = "safe_calculator"
    description = "Add numbers."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input):
        return TextResult(result=f"sum:{tool_input.input}")


class _DeniedTool(AbstractTool):
    name = "shell"
    description = "Shell."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL
    required_capability = "shell.exec"

    async def acall(self, tool_input):
        return TextResult(result="should-not-run")


class _ResearchWorker(BaseAgent):
    """Worker with its own memory and a two-tool registry."""

    def __init__(self):
        self.memory = WorkingMemory()
        self.stateless = True
        registry = ToolRegistry()
        registry.register_tool(_AllowedTool())
        registry.register_tool(_DeniedTool())
        self.tool_executor = ToolExecutor(
            registry, BasicSecurityManager(capability_bag=None)
        )

    async def arun(self, user_input: str) -> str:
        self.memory.add_message(Message(role="user", content=user_input))
        # Exercise the attenuated bag: calculator allowed, shell denied.
        calc = await self.tool_executor.aexecute("safe_calculator", "2+2")
        try:
            await self.tool_executor.aexecute("shell", "echo pwn")
            shell = "shell-leaked"
        except ToolInvocationError as exc:
            shell = f"denied:{exc.kind.value}"
        self.memory.add_message(Message(role="assistant", content=f"{calc}|{shell}"))
        return f"finding={calc}; shell={shell}"


async def main() -> int:
    parent_bag = CapabilityBag.from_grants(
        tools=["safe_calculator", "researcher"],
        models=["demo-model"],
    )
    # Explicit child request: subset of parent (no shell).
    child_bag = CapabilityBag.from_grants(tools=["safe_calculator"])

    comm = InMemoryCommunicator()
    comm.register_agent("manager")
    comm.register_agent("researcher")

    worker = _ResearchWorker()
    # Plant prior history that isolation must erase.
    worker.memory.add_message(Message(role="user", content="SECRET_PRIOR"))

    tool = WorkerAgentTool(
        worker,
        name="researcher",
        description="Isolated research worker.",
        side_effect=SideEffect.READ_ONLY,
        parent_bag=parent_bag,
        worker_bag=child_bag,
        communicator=comm,
        parent_agent_id="manager",
    )

    result = await tool.acall(WorkerSubtaskInput(subtask="What is 2+2?"))
    print("summary:", result.render())
    print("provenance:", result.worker_name, result.delegation_id, result.ok)
    print("worker memory after return:", worker.memory.get_history())

    msg = comm.receive_message("manager")
    if msg is None:
        print("communicator: FAIL (no message)")
        return 1
    if msg.metadata.get(WORKER_SUMMARY_MARKER_KEY) is not True:
        print("communicator: FAIL (missing summary marker)")
        return 1
    print("communicator content:", msg.content)
    print("communicator metadata keys:", sorted(msg.metadata))

    # Widen attempt must fail at spawn.
    widen = CapabilityBag.from_grants(tools=["safe_calculator", "shell"])
    bad = WorkerAgentTool(
        _ResearchWorker(),
        name="bad_worker",
        description="Tries to widen.",
        parent_bag=parent_bag,
        worker_bag=widen,
    )
    try:
        await bad.acall(WorkerSubtaskInput(subtask="nope"))
        print("widen: UNEXPECTED SUCCESS")
        return 1
    except CapabilityAttenuationError as exc:
        print("widen blocked:", type(exc).__name__)

    print("demo_multi_agent_isolation: OK")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
