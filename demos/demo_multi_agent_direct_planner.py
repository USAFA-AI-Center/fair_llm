# demo_multi_agent_direct_planner.py
import asyncio
import logging

"""
This script demonstrates two powerful features of the FAIR-LLM framework:

1.  **DirectToolPlanner for Zero-LLM-Overhead Workers:**
    In a typical multi-agent system, every worker agent uses a ReAct planner
    that makes LLM calls just to "decide" to use its only tool. This is wasteful.
    The DirectToolPlanner eliminates that overhead entirely — it deterministically
    routes input to the single tool with zero LLM calls. The only agent that
    needs the LLM for reasoning is the Manager.

2.  **Automatic Context Window Usage Warnings:**
    The framework now monitors how much of a model's context window is consumed
    by the prompt. When usage exceeds 50%, a warning is logged. This demo enables
    logging so you can observe these warnings in real time, helping you catch
    prompts that are too large before they degrade model performance.

The scenario: A user asks a math question that requires both basic arithmetic
and symbolic calculus. The Manager agent analyzes the request and delegates
sub-tasks to specialized workers — a Calculator and a Calculus expert — each
powered by a DirectToolPlanner for maximum efficiency.
"""

# --- Step 1: Import all necessary components ---
from fairlib import (
    HuggingFaceAdapter,
    ToolRegistry,
    SafeCalculatorTool,
    ToolExecutor,
    WorkingMemory,
    SimpleAgent,
    DirectToolPlanner,
    ManagerPlanner,
    HierarchicalAgentRunner,
)
from fairlib.modules.action.tools.advanced_calculus_tool import AdvancedCalculusTool


def create_direct_worker(tool, role_description):
    """
    Factory function that creates a worker agent using DirectToolPlanner.

    Unlike the standard create_agent() helper that gives each worker a full
    ReAct planner (costing 2+ LLM calls per task), this function uses
    DirectToolPlanner for a deterministic input -> tool -> output flow
    with zero LLM calls. The LLM is still passed to SimpleAgent (required
    by the interface) but is never invoked by the DirectToolPlanner.
    """
    tool_registry = ToolRegistry()
    tool_registry.register_tool(tool)

    # The key difference: DirectToolPlanner routes directly to the tool
    # with no LLM reasoning step. It only needs the tool's name.
    planner = DirectToolPlanner(tool.name)
    executor = ToolExecutor(tool_registry)
    memory = WorkingMemory()

    agent = SimpleAgent(
        llm=None,  # No LLM needed — DirectToolPlanner never calls one
        planner=planner,
        tool_executor=executor,
        memory=memory,
        stateless=True,  # Workers don't maintain history between tasks
    )
    agent.role_description = role_description
    return agent


async def main():
    """
    Sets up and runs the multi-agent team with DirectToolPlanner workers.
    """
    # --- Step 2: Enable logging to observe context window warnings ---
    # The framework logs a WARNING when the prompt consumes >= 50% of the
    # model's context window. We configure logging so these warnings are
    # visible in the console output.
    logging.basicConfig(
        level=logging.WARNING,
        format="%(name)s [%(levelname)s] %(message)s",
    )
    # Also show INFO-level logs from the planners and agent runner so we
    # can see the delegation flow and DirectToolPlanner routing messages.
    logging.getLogger("fairlib.modules.planning.direct_planner").setLevel(logging.INFO)
    logging.getLogger("fairlib.modules.agent.multi_agent_runner").setLevel(logging.INFO)

    # --- Step 3: Initialize the LLM ---
    # Only the Manager agent will use the LLM for reasoning. The workers
    # use DirectToolPlanner, so they never touch the LLM.
    print("Initializing LLM (only used by the Manager agent)...")
    llm = HuggingFaceAdapter("dolphin3-qwen25-3b")

    # --- Step 4: Create Specialized Worker Agents ---
    # Each worker has exactly one tool, making them ideal candidates for
    # DirectToolPlanner. Compare this with demo_multi_agent.py where workers
    # use ReActPlanner and waste 2+ LLM calls per delegation.

    print("\nBuilding the agent team with DirectToolPlanner workers...")

    # The Calculator: handles basic arithmetic (addition, multiplication, etc.)
    calculator_worker = create_direct_worker(
        SafeCalculatorTool(),
        "A calculator agent that performs basic arithmetic operations like "
        "addition, subtraction, multiplication, and division.",
    )

    # The Calculus Expert: handles derivatives and integrals
    calculus_worker = create_direct_worker(
        AdvancedCalculusTool(),
        "A calculus agent that computes symbolic derivatives and integrals. "
        "Input should be in functional form, e.g. 'derivative(x**3, x)' or "
        "'integral(sin(x), x)'.",
    )

    workers = {
        "Calculator": calculator_worker,
        "CalculusExpert": calculus_worker,
    }

    print(f"Workers created: {list(workers.keys())}")
    print("  - Calculator:     DirectToolPlanner -> SafeCalculatorTool")
    print("  - CalculusExpert: DirectToolPlanner -> AdvancedCalculusTool")

    # --- Step 5: Create the Manager Agent ---
    # The Manager is the ONLY agent that uses the LLM. It analyzes requests
    # and delegates sub-tasks to the appropriate worker.
    manager_memory = WorkingMemory()
    manager_planner = ManagerPlanner(llm, workers)

    # The manager has no ToolExecutor — its only "tool" is delegation.
    manager_agent = SimpleAgent(llm, manager_planner, None, manager_memory)

    # --- Step 6: Initialize the Hierarchical Runner ---
    team_runner = HierarchicalAgentRunner(manager_agent, workers)

    # --- Step 7: Run example queries ---
    print("\n" + "=" * 70)
    print("  Multi-Agent Team with DirectToolPlanner — Demo")
    print("=" * 70)
    print("\nThe Manager (LLM-powered) delegates to workers that use")
    print("DirectToolPlanner for zero-LLM-overhead tool execution.\n")
    print("Try queries like:")
    print("  - 'What is 1024 / 16?'")
    print("  - 'What is the derivative of x**3 + 2*x?'")
    print("  - 'Calculate 25 * 4 and then find the derivative of x**2.'")
    print("\nType 'exit' to quit.\n")

    while True:
        try:
            user_input = input("You: ")
            if user_input.lower() in ["exit", "quit"]:
                print("Goodbye!")
                break

            # Reset manager memory for each new query so prior conversations
            # don't accumulate and trigger context window warnings prematurely.
            manager_agent.memory.clear()

            final_answer = await team_runner.arun(user_input)
            print(f"\nAgent: {final_answer}\n")

        except KeyboardInterrupt:
            print("\nExiting...")
            break


if __name__ == "__main__":
    asyncio.run(main())
