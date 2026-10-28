# <NOT_REVIEWED>
"""
Isolate a worker agent and narrow what it may do with a capability bag.

Overview:
    A manager delegates an arithmetic subtask to a calculator worker under a
    parent CapabilityBag. The worker starts each delegation with fresh memory,
    is denied a tool the bag does not grant, and cannot be given a wider bag.

Teaches:
    - build_worker_manager and WorkerAgentTool: a manager that delegates to a
        worker wrapped as a tool
    - CapabilityBag: the tools and models a run is granted; a worker bag may
        only narrow it, or the spawn raises CapabilityAttenuationError
    - InMemoryCommunicator: receives the worker's summary, not its transcript

You will see:
    The refusal of a bagged manager built without capability_bag, the
    manager's answer, the summary with its provenance, "prior history leaked
    into worker: False", the denied shell call, and the blocked widening.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/demo_multi_agent_isolation.py
"""

from __future__ import annotations

import asyncio
import os
import sys

from fairlib import (
    WORKER_SUMMARY_MARKER_KEY,
    AbstractChatModel,
    AbstractTool,
    BasicSecurityManager,
    CapabilityAttenuationError,
    CapabilityBag,
    ConfigurationError,
    HuggingFaceAdapter,
    InMemoryCommunicator,
    Message,
    ReActPlanner,
    SafeCalculatorTool,
    SideEffect,
    SimpleAgent,
    StringInput,
    TextResult,
    ToolExecutor,
    ToolInvocationError,
    ToolOutput,
    ToolRegistry,
    WorkerAgentTool,
    WorkerSubtaskInput,
    WorkingMemory,
    build_worker_manager,
    has_marker,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")


class _ShellTool(AbstractTool):
    """Ungranted tool used to demonstrate capability denial."""

    name = "shell"
    description = "Run a shell command (should be denied under the bag)."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL
    required_capability = "shell.exec"

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        return TextResult(result="should-not-run")


def create_worker(llm: AbstractChatModel) -> SimpleAgent:
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    registry.register_tool(_ShellTool())
    return SimpleAgent(
        llm,
        ReActPlanner(llm, registry),
        WorkingMemory(),
        tool_executor=ToolExecutor(
            registry, BasicSecurityManager(capability_bag=None)
        ),
        stateless=True,
    )


class _ShellProbeWorker(SimpleAgent):
    """Demo-local worker that only probes shell denial under the child bag."""

    async def arun(self, user_input, **kwargs):  # type: ignore[override]
        try:
            await self.tool_executor.aexecute("shell", {"command": "echo pwn"})
            return "shell-leaked"
        except ToolInvocationError as exc:
            return f"denied:{exc.kind.value}"


def _shell_probe_worker(llm: AbstractChatModel) -> _ShellProbeWorker:
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    registry.register_tool(_ShellTool())
    return _ShellProbeWorker(
        llm,
        ReActPlanner(llm, registry),
        WorkingMemory(),
        tool_executor=ToolExecutor(
            registry, BasicSecurityManager(capability_bag=None)
        ),
        stateless=True,
    )


async def main() -> int:
    print(f"Loading model {MODEL_NAME!r} ...")
    llm = HuggingFaceAdapter(model_name=MODEL_NAME)
    model_id = llm.describe_config().model_name

    parent_bag = CapabilityBag.from_grants(
        tools=["safe_calculator", "researcher"],
        models=[model_id],
    )

    worker = create_worker(llm)
    # Plant prior history that isolation must erase on the first delegation.
    worker.memory.add_message(Message(role="user", content="SECRET_PRIOR"))

    researcher = WorkerAgentTool(
        worker,
        name="researcher",
        description=(
            "Isolated research worker with a calculator. "
            "Use for arithmetic subtasks only."
        ),
        side_effect=SideEffect.READ_ONLY,
    )

    print("\n--- A bagged manager names the bag its workers run under ---")
    bagged = BasicSecurityManager(capability_bag=parent_bag)
    try:
        build_worker_manager(llm, [researcher], security_manager=bagged)
    except ConfigurationError as exc:
        print(f"refused: ConfigurationError: {exc}")
    communicator = InMemoryCommunicator()
    manager = build_worker_manager(
        llm,
        [researcher],
        security_manager=bagged,
        capability_bag=parent_bag,
        communicator=communicator,
        max_steps=6,
    )
    print("workers' bag:", researcher.parent_bag)
    print("equal to the bag passed:", researcher.parent_bag == parent_bag)

    print("\n--- Delegation under capability bag ---")
    answer = await manager.arun(
        "Use the researcher worker to compute 17+25. Reply with only the number."
    )
    print("manager answer:", answer)

    print("\n--- Communicator summary handoff ---")
    msg = communicator.receive_message("manager")
    delegated = msg is not None
    if msg is None:
        print("communicator: no summary (manager may not have delegated)")
    else:
        print("communicator content:", msg.content)
        print(
            "communicator marker:",
            has_marker(msg, WORKER_SUMMARY_MARKER_KEY),
        )
        print(
            "provenance:",
            msg.metadata.get("worker_name"),
            msg.metadata.get("delegation_id"),
            msg.metadata.get("ok"),
        )

    history = worker.memory.get_history()
    leaked = any("SECRET_PRIOR" in (m.content or "") for m in history)
    print("prior history leaked into worker:", leaked)
    if not delegated:
        print("isolation: SKIP (no WorkerAgentTool delegation observed)")
    elif leaked:
        print("isolation: FAIL")
        return 1
    else:
        print("isolation: prior history cleared on delegation")

    print("\n--- Shell denial under attenuated bag ---")
    probe = WorkerAgentTool(
        _shell_probe_worker(llm),
        name="probe",
        description="Probe worker.",
        parent_bag=parent_bag,
    )
    result = await probe.acall(WorkerSubtaskInput(subtask="probe"))
    print("shell probe:", result.summary)
    print(
        "provenance:",
        result.worker_name,
        result.delegation_id,
        result.ok,
    )
    if "denied" not in result.summary:
        print("shell denial: FAIL")
        return 1

    print("\n--- Widen attempt must fail at spawn ---")
    widen = CapabilityBag.from_grants(
        tools=["safe_calculator", "shell"],
        models=[model_id],
    )
    bad = WorkerAgentTool(
        create_worker(llm),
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

    print("\ndemo_multi_agent_isolation: OK")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
