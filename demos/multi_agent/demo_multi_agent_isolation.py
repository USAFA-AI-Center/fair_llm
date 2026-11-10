# <NOT_REVIEWED>
# demos/multi_agent/demo_multi_agent_isolation.py
"""
Isolate a worker agent and narrow what it may do with a capability bag.

Overview:
    A manager delegates an arithmetic subtask to a calculator worker under a
    parent CapabilityBag, and the worker runs each delegation on a fresh
    session log. A second worker holds a shell tool but runs under a bag of
    its own that grants only the calculator: asked to list files, its model
    calls the shell and the executor refuses the call. A worker bag that
    grants more than the parent is refused when the delegation spawns.

Teaches:
    - build_worker_manager and WorkerAgentTool: a manager that delegates to a
        worker wrapped as a tool
    - CapabilityBag: the tools and models a run is granted;
        WorkerAgentTool(worker_bag=) narrows it for one worker, and a worker
        bag that widens it raises CapabilityAttenuationError at the spawn
    - CapabilityDeniedEvent: the refusal on the worker's own bus, naming the
        tool and the reason
    - InMemoryCommunicator: receives the worker's summary, not its transcript
    - build_worker_manager(parent_agent_id=): the communicator id the
        workers' summaries are addressed to
    - SimpleAgent.session_log: the worker's own log, which WorkerAgentTool
        sets aside for each delegation's fresh one and gives back after

You will see:
    The refusal of a bagged manager built without capability_bag, the bag
    the workers run under, the manager's answer, the summary received under
    the id "lead" with its metadata, the worker's own session log before the
    delegation (a planted prior turn) and after it (the same turn, and
    nothing of the delegation), the shell worker's narrower bag, the shell
    call its model made and the refusal it got, the manager's answer, and
    the blocked widening.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/multi_agent/demo_multi_agent_isolation.py
"""

from __future__ import annotations

import asyncio
import os

from fairlib import (
    AbstractTool,
    CapabilityAttenuationError,
    CapabilityBag,
    CapabilityDeniedEvent,
    ChatModel,
    Commit,
    ConfigurationError,
    HuggingFaceAdapter,
    InMemoryCommunicator,
    LocalWorkspace,
    Message,
    ReActPlanner,
    SecurityManager,
    SideEffect,
    SimpleAgent,
    SimpleCalculatorTool,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolCallPreEvent,
    ToolExecutor,
    ToolOutput,
    ToolRegistry,
    WorkerAgentTool,
    build_worker_manager,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")


class _ShellTool(AbstractTool):
    """A shell tool whose body never runs: the one bag that grants it is refused at the spawn."""

    name = "shell"
    description = "Run a shell command on this host and return its output."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL
    required_capability = "shell.exec"

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=f"ran: {tool_input.input}")


def create_worker(llm: ChatModel) -> SimpleAgent:
    registry = ToolRegistry()
    registry.register_tool(SimpleCalculatorTool())
    registry.register_tool(_ShellTool())
    return SimpleAgent(
        llm,
        ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(
            registry, SecurityManager(LocalWorkspace(), capability_bag=None)
        ),
    )


def print_worker_log(worker: SimpleAgent) -> None:
    history = list(worker.transcript.messages)
    if not history:
        print("  (empty)")
    for message in history:
        print(f"  {message.role}: {(message.text or '')[:120]}")


async def main() -> None:
    print(f"Loading model {MODEL_NAME!r} ...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 512}
    )
    model_id = llm.describe_config().model_name

    parent_bag = CapabilityBag.from_grants(
        tools=["simple_calculator", "researcher", "operator", "bad_worker"],
        models=[model_id],
    )

    worker = create_worker(llm)
    # Plant a prior turn in the worker's own log that no delegation may read.
    await worker.session_log.append([Commit("user", Message.user("SECRET_PRIOR"))])
    print("\n--- Worker session log before the delegation ---")
    print_worker_log(worker)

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
    # The manager runs bounded and isolated work on the workspace it is given, here this host.
    bagged = SecurityManager(LocalWorkspace(), capability_bag=parent_bag)
    try:
        build_worker_manager(llm, [researcher], security_manager=bagged)
    except ConfigurationError as exc:
        print(f"refused: ConfigurationError: {exc}")
    # The manager's communicator id is "lead": every worker summary is
    # addressed to it, and the demo reads the summary back under that id.
    communicator = InMemoryCommunicator()
    manager = build_worker_manager(
        llm,
        [researcher],
        security_manager=bagged,
        capability_bag=parent_bag,
        communicator=communicator,
        parent_agent_id="lead",
        max_steps=6,
    )
    print("workers' bag:", researcher.parent_bag)

    print("\n--- Delegation under capability bag ---")
    answer = await manager.arun("What is 17 + 25? Reply with only the number.")
    print("manager answer:", answer)

    print("\n--- Communicator summary handoff to 'lead' ---")
    msg = await communicator.areceive_message("lead")
    if msg is None:
        print("communicator: no summary for 'lead' (the manager did not delegate)")
    else:
        print("communicator content:", msg.text)
        print("communicator metadata:", msg.metadata)

    # WorkerAgentTool runs each delegation on a fresh session log and gives
    # the worker its own log back after: the planted turn never reaches the
    # worker's model, and the delegation leaves no transcript in the worker's
    # log. Only the summary goes back.
    print("\n--- Worker session log after the delegation ---")
    print_worker_log(worker)

    print("\n--- A worker under a narrower bag asks for the shell ---")
    shell_worker = create_worker(llm)
    shell_worker.events.subscribe(
        ToolCallPreEvent,
        lambda event: print(f"worker calls: {event.tool_name} {event.tool_input}"),
    )
    shell_worker.events.subscribe(
        CapabilityDeniedEvent,
        lambda event: print(f"refused: {event.tool_name}: {event.reason}"),
    )
    operator = WorkerAgentTool(
        shell_worker,
        name="operator",
        description="Worker with a shell: runs commands on this host.",
        worker_bag=CapabilityBag.from_grants(
            tools=["simple_calculator"], models=[model_id]
        ),
    )
    print("operator's bag:", operator.worker_bag)
    operator_manager = build_worker_manager(
        llm, [operator], capability_bag=parent_bag, max_steps=6
    )
    answer = await operator_manager.arun("List the files in the current folder.")
    print("manager answer:", answer)

    print("\n--- Widen attempt must fail at spawn ---")
    widen = CapabilityBag.from_grants(
        tools=["simple_calculator", "shell"],
        models=[model_id],
    )
    bad = WorkerAgentTool(
        create_worker(llm),
        name="bad_worker",
        description="Worker with a calculator. Use for arithmetic subtasks only.",
        worker_bag=widen,
    )
    widening_manager = build_worker_manager(
        llm, [bad], capability_bag=parent_bag, max_steps=6
    )
    try:
        answer = await widening_manager.arun(
            "Use the bad_worker worker to compute 2+2. Reply with only the number."
        )
        print("no delegation, manager answer:", answer)
    except CapabilityAttenuationError as exc:
        print(f"widen blocked: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    asyncio.run(main())
