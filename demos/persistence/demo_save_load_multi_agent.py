# <REVIEWED_APPROVED>
"""
Save a manager and its workers to one file and load the whole team back.

Overview:
    A manager delegates to two workers: a Calculator with SafeCalculatorTool
    and a Calculus worker with AdvancedCalculusTool. The team is saved to one
    YAML file, the file is read back as a typed MultiAgentConfigDocument and
    an outline of it is printed, and the team is loaded back from it. The
    loaded manager answers an arithmetic question and a calculus question,
    handing each to the worker that fits it.

Teaches:
    - save_multi_agent_config: a manager and its workers to one file
    - load_multi_agent: the file back to a working team, on the model you pass
    - The team file: the manager section, with each worker under
        manager.workers by name
    - AgentFactory.read_document: a file parsed into a typed document, a
        MultiAgentConfigDocument for a team, read by its fields

You will see:
    The file's path, the document type read_document gives it, and, for each
    worker, its name, description, tools and role as the file holds them.
    Then each delegation the loaded manager makes (the worker, the task it
    was given, what came back) and the answer to each question. The file
    stays in demos/persistence/outputs/.

Prerequisites:
    - Packages: pip install "fair-llm[local,math]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b

Run:
    python demos/persistence/demo_save_load_multi_agent.py
"""

import asyncio
from pathlib import Path

from fairlib import (
    AbstractTool,
    AdvancedCalculusTool,
    AgentFactory,
    ChatModel,
    HuggingFaceAdapter,
    MultiAgentConfigDocument,
    PromptBuilder,
    ReActPlanner,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    WorkerAgentTool,
    WorkingMemory,
    build_worker_manager,
    load_multi_agent,
    save_multi_agent_config,
)

QUESTIONS = [
    "What is 12 times 7?",
    "What is the derivative of x**3 with respect to x?",
]

OUTPUTS = Path(__file__).parent / "outputs"


def build_worker(llm: ChatModel, tool: AbstractTool, role: str) -> SimpleAgent:
    """A worker agent with one tool and a one-sentence role."""
    registry = ToolRegistry()
    registry.register_tool(tool)
    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(role)
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        max_steps=5,
        stateless=True,
    )


def on_delegation(event: ToolCallPostEvent) -> None:
    """Print one delegation: the worker, the task it was given, what came back."""
    print(f"  [manager -> {event.tool_name}] task: {event.tool_input}")
    print(f"  [{event.tool_name} returned] {event.observation}")


async def main() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    path = OUTPUTS / "math_team.yaml"
    llm = ChatModel(
        HuggingFaceAdapter("qwen25-7b", do_sample=False), options={"max_tokens": 512}
    )

    calculator = build_worker(
        llm, SafeCalculatorTool(), "You are a calculator who does arithmetic."
    )
    calculus = build_worker(
        llm,
        AdvancedCalculusTool(),
        "You are a mathematician who computes derivatives and integrals.",
    )
    manager_prompts = PromptBuilder()
    manager_prompts.role_definition = RoleDefinition(
        "You lead a math team and hand each question to the worker that fits it."
    )
    manager = build_worker_manager(
        llm,
        [
            WorkerAgentTool(calculator, name="Calculator", description="Arithmetic."),
            WorkerAgentTool(
                calculus, name="Calculus", description="Derivatives and integrals."
            ),
        ],
        prompt_builder=manager_prompts,
    )

    save_multi_agent_config(manager, str(path))
    print(f"Saved the team to {path}\n")
    # read_document gives an AgentConfigDocument for one agent's file and a
    # MultiAgentConfigDocument for a team's.
    document = AgentFactory.read_document(str(path))
    print(f"{path.name} reads as a {type(document).__name__}.")
    if isinstance(document, MultiAgentConfigDocument):
        print("manager.workers in the file:")
        for name, worker in document.manager.workers.items():
            print(f"  {name}")
            print(f"    description: {worker.description}")
            print(f"    agent.tools: {worker.agent.tools}")
            role = worker.prompts.content.role_definition
            print(f"    prompts.content.role_definition: {role}")

    # A tool of your own is loaded through AgentFactory(llm, tool_classes=...),
    # which lists every class a file may build.
    team = load_multi_agent(str(path), llm)
    print(f"\nLoaded the team from {path.name}.")
    team.events.subscribe(ToolCallPostEvent, on_delegation)

    for question in QUESTIONS:
        print(f"\nQuestion: {question}")
        answer = await team.arun(question)
        print(f"Answer: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
