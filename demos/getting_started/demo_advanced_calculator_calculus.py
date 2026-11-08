# <REVIEWED_APPROVED>
"""
An agent does arithmetic and calculus with two tools.

Overview:
    A SimpleAgent answers the math questions you type, choosing
    SafeCalculatorTool for arithmetic and AdvancedCalculusTool for
    derivatives and integrals. Symbolic input (d/dx, the integral sign)
    reaches the agent as typed, and the model fills the calculus tool's
    fields from it: the operation, the expression, the variable and, for a
    definite integral, the bounds. Every question starts from a clean history.

Teaches:
    - SafeCalculatorTool and AdvancedCalculusTool: arithmetic and symbolic
        calculus tools
    - ToolRegistry: one agent with several tools; the model picks one per
        question
    - ToolCallPostEvent: each tool call as it happens
    - CalculusResult: the calculus tool's typed result, read from the
        event's output field rather than parsed from the observation text

You will see:
    For each question, one [tool] line per call with its input and result,
    a [calculus] line with the CalculusResult fields when the calculus tool
    answered, and the agent's answer. Type exit or quit to end.

Prerequisites:
    - Packages: pip install "fair-llm[local,math]"
    - Hardware: a GPU with about 30 GB
    - Model: qwen25-14b

Run:
    python demos/getting_started/demo_advanced_calculator_calculus.py
"""

import asyncio
import sys

from fairlib import (
    AdvancedCalculusTool,
    CalculusResult,
    ChatModel,
    HuggingFaceAdapter,
    ReActPlanner,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
)


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print one tool call: the tool, the input the agent chose, and its result."""
    status = "ok" if event.succeeded else "failed"
    print(
        f"  [tool] {event.tool_name}({event.tool_input!r}) -> {status}: {event.observation}"
    )
    # The typed result rides on the event as output: read its fields, not
    # the observation text the model reads.
    if isinstance(event.output, CalculusResult):
        result = event.output
        print(
            f"  [calculus] operation={result.operation} expression={result.expression} "
            f"variable={result.variable} lower={result.lower} upper={result.upper} "
            f"value={result.value}"
        )


async def main():
    """
    Main entry point for the demo agent.
    This sets up the brain, memory, planner, tools, and interaction loop.
    """
    print("Initializing the Advanced Calculator + Calculus Agent...")

    # === (a) Brain: Language Model ===
    # qwen25-14b (Qwen2.5-14B-Instruct). The 7B model misplaces the closing parenthesis of a
    # nested calculus command inside its JSON tool_input (it writes 1")} for
    # 1)"}), so the calculus tool never sees a valid command; the 14B model
    # writes the command correctly.
    llm = ChatModel(HuggingFaceAdapter("qwen25-14b", do_sample=False))

    # === (b) Toolbelt: Register both calculator and calculus tools ===
    tool_registry = ToolRegistry()

    calculator_tool = SafeCalculatorTool()
    calculus_tool = AdvancedCalculusTool()

    # Register tools with the registry
    tool_registry.register_tool(calculator_tool)
    tool_registry.register_tool(calculus_tool)

    print(
        f"Registered tools: {[tool.name for tool in tool_registry.get_all_tools().values()]}"
    )

    # === (c) Hands: Tool Executor ===
    executor = ToolExecutor(tool_registry)

    # === (d) Memory: Conversation Context ===
    # The agent keeps the conversation in a session log of its own, so there
    # is nothing to build here; a compactor= would bound what the model reads.

    # === (e) Mind: Reasoning Engine ===
    # The ReActPlanner turns the request and the conversation so far into the
    # next step. The model replies in the default JSON reply format, one
    # action per turn.
    planner = ReActPlanner(llm, tool_registry)

    # modify the default role a bit:
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are an advanced expert mathematical calculator whose job it is to perform calculations.\n"
        "You must reason step-by-step to determine the best course of action. If a user's request requires "
        "multiple steps or tools, you must break it down and execute them sequentially.\n"
        "Always compute with a tool rather than from memory. Answer only the user's latest "
        "request, and write the final answer on a single line of plain text: no LaTeX, no "
        "backslashes, no markup; write pi as pi and powers as x**2."
    )

    # === (f) Assemble the Agent ===
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        max_steps=10,  # Limit reasoning loops to prevent runaway execution
    )

    # Observability: the agent publishes a typed event after every tool call.
    agent.events.subscribe(ToolCallPostEvent, on_tool_call)

    print("Agent is ready to work.")
    print("You can enter either plain math commands or symbolic math expressions.")
    print("Examples of supported queries:")
    print("  - 'What is (50 + 25) / 5?'                (basic arithmetic)")
    print("  - 'derivative(x**3 + sin(x), x)'          (functional form)")
    print("  - '∫(x**3 + sin(x)) dx'                   (symbolic indefinite integral)")
    print("  - 'integral(1/(1 + x**2), x, 0, 1)'       (definite integral, functional)")
    print("  - '∫0 to 1 (1 / (1 + x**2)) dx'           (symbolic definite integral)")
    print("  - 'd/dx x**2 + sin(x)'                    (symbolic derivative)")
    print("\nType 'exit' or 'quit' to end the session.")

    # === (g) Interaction Loop ===
    while True:
        try:
            user_input = input("You: ")
            if not sys.stdin.isatty():
                # Piped input is not echoed by the terminal; show the question.
                print(user_input)
            if user_input.lower() in ["exit", "quit"]:
                print("Agent: Goodbye!")
                break

            # Each question is a separate calculation, so a reset starts every
            # run from an empty session log; carried-over results otherwise
            # leak into the next answer ("15.0, pi/4" for a question about the
            # integral alone).
            await agent.session_log.reset()

            # Run the agent's full Reason+Act cycle
            agent_response = await agent.arun(user_input)
            print(f"Agent: {agent_response}")

        except (EOFError, KeyboardInterrupt):
            # End of piped input or Ctrl-C: the session is over.
            print("\nAgent: Session ended.")
            break
        except Exception as e:
            print(f"Agent error: {e}")


# Entrypoint for script execution
if __name__ == "__main__":
    asyncio.run(main())
