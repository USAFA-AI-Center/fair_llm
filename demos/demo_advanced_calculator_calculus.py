# <NOT_REVIEWED>
"""
An agent does arithmetic and calculus with two tools.

Overview:
    A SimpleAgent answers the math questions you type, choosing
    SafeCalculatorTool for arithmetic and AdvancedCalculusTool for
    derivatives and integrals. Symbolic input (d/dx, the integral sign) is
    rewritten into the calculus tool's call syntax before the agent sees it,
    and every question starts from a clean history.

Teaches:
    - SafeCalculatorTool and AdvancedCalculusTool: arithmetic and symbolic
        calculus tools
    - ToolRegistry: one agent with several tools; the model picks one per
        question
    - ToolCallPostEvent: each tool call as it happens

You will see:
    For each question, the rewritten form when the input was symbolic, one
    [tool] line per call with its input and result, and the agent's answer.
    Type exit or quit to end.

Prerequisites:
    - Packages: pip install "fair-llm[local,math]"
    - Hardware: a GPU with about 30 GB
    - Model: qwen25-14b

Run:
    python demos/demo_advanced_calculator_calculus.py
"""

import asyncio
import re
import sys

from fairlib import (
    AdvancedCalculusTool,
    HuggingFaceAdapter,
    ReActPlanner,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)

# SafeCalculatorTool is a built-in tool while AdvancedCalculusTool is a tool
# we built to extend beyond our basic built-in tools; both come from the
# fairlib root above. The parser below rewrites symbolic input (the integral
# sign, "d/dx") before the agent sees it.


def _parse_math_expression(expr: str) -> str:
    """Rewrite one symbolic calculus form into the calculus tool's call syntax.

    The integral sign is U+222B. These forms are rewritten, in this order:

        d/dx x**2 + sin(x)                 becomes derivative(x**2 + sin(x), x)
        integral sign (x * sin(x**2)) dx   becomes integral(x * sin(x**2), x)
        integral sign 0 to 2 (x**2 + 1) dx becomes integral(x**2 + 1, x, 0, 2)

    A fourth form takes the limits written in plain digits right after the
    integral sign, the lower one optionally inside the subscript parentheses
    U+208D and U+208E and the upper one optionally inside the superscript
    parentheses U+207D and U+207E, then the parenthesised expression and dx;
    it becomes integral(expr, x, lower, upper), and a limit left out is
    written as None. Limits in subscript or superscript digits (U+2080 to
    U+2089, U+00B2 and the like) are not decimal digits to these patterns,
    so such a line is not rewritten. Any other text is returned unchanged.
    """
    expr = expr.strip()

    deriv_match = re.match(r"d/d([a-zA-Z])\s+(.+)", expr)
    if deriv_match:
        var = deriv_match.group(1)
        inner_expr = deriv_match.group(2)
        return f"derivative({inner_expr.strip()}, {var})"

    indef_match = re.match(r"\u222b\s*\((.+)\)\s*d([a-zA-Z])", expr)
    if indef_match:
        inner_expr = indef_match.group(1)
        var = indef_match.group(2)
        return f"integral({inner_expr.strip()}, {var})"

    def_match = re.match(
        r"\u222b\s*([-\d\.]+)\s*to\s*([-\d\.]+)\s*\((.+)\)\s*d([a-zA-Z])", expr
    )
    if def_match:
        a = def_match.group(1)
        b = def_match.group(2)
        inner_expr = def_match.group(3)
        var = def_match.group(4)
        return f"integral({inner_expr.strip()}, {var}, {a}, {b})"

    bracketed_match = re.match(
        r"\u222b\u208d?([-\d\.]+)?\u208e?\u207d?([-\d\.]+)?\u207e?"
        r"\s*\((.+)\)\s*d([a-zA-Z])",
        expr,
    )
    if bracketed_match:
        a = bracketed_match.group(1)
        b = bracketed_match.group(2)
        inner_expr = bracketed_match.group(3)
        var = bracketed_match.group(4)
        return f"integral({inner_expr.strip()}, {var}, {a}, {b})"

    return expr


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print one tool call: the tool, the input the agent chose, and its result."""
    status = "ok" if event.succeeded else "failed"
    print(
        f"  [tool] {event.tool_name}({event.tool_input!r}) -> {status}: {event.observation}"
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
    llm = HuggingFaceAdapter("qwen25-14b")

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
    memory = WorkingMemory()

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
        memory=memory,
        max_steps=10,  # Limit reasoning loops to prevent runaway execution
        # Each question is a separate calculation, so every run starts from a
        # clean history; carried-over results otherwise leak into the next
        # answer ("15.0, pi/4" for a question about the integral alone).
        stateless=True,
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

            # Run the agent's full Reason+Act cycle
            parsed_input = _parse_math_expression(user_input)
            if parsed_input != user_input:
                print(f"  (parsed the symbolic form into: {parsed_input})")
            agent_response = await agent.arun(parsed_input)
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
