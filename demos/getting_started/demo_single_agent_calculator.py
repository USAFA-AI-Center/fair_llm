# <REVIEWED_APPROVED>
"""
The smallest complete agent: one model, one calculator tool, a chat loop.

Overview:
    A SimpleAgent is assembled from its parts and answers math questions typed
    at the prompt, calling the calculator for the arithmetic. Type exit to quit.

Teaches:
    - ChatModel(HuggingFaceAdapter(...)): the language model
    - ToolRegistry, SafeCalculatorTool, ToolExecutor: the tools and what runs them
    - ReActPlanner: the reasoning step
    - SimpleAgent.session_log: the conversation the agent keeps on its own
    - SimpleAgent.arun: one user turn through the reason-act loop

You will see:
    Each calculator call (the tool, the input the agent chose, the result)
    printed before the agent's answer.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b

Run:
    python demos/getting_started/demo_single_agent_calculator.py
"""

import asyncio

# --- Step 1: Import the necessary framework components ---
# We import everything needed to build a single agent from the ground up.
from fairlib import (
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


async def main():
    """
    The main function to assemble and run our single agent.
    """
    print("Initializing a single agent for demonstration...")

    # --- Step 2: Assemble the Agent's "Anatomy" ---
    # An agent is composed of several key parts, which we instantiate here.

    # a) The "Brain": The Language Model
    llm = ChatModel(HuggingFaceAdapter("qwen25-7b", do_sample=False))

    # b) The "Toolbelt": The Tool Registry and Tools
    # The registry holds all the tools the agent can use.
    tool_registry = ToolRegistry()

    # We create an instance of our safe calculator and register it.
    calculator_tool = SafeCalculatorTool()
    tool_registry.register_tool(calculator_tool)

    print(
        f"Agent's tools: {[tool.name for tool in tool_registry.get_all_tools().values()]}"
    )

    # c) The "Hands": The Tool Executor
    # This component is responsible for actually running the tool that the agent decides to use.
    executor = ToolExecutor(tool_registry)

    # d) The "Memory": The Agent's Session Log
    # The agent keeps the current conversation in a session log of its own,
    # so there is nothing to build here.

    # e) The "Mind": The Planner
    # The ReActPlanner is responsible for the agent's reasoning process. It takes
    # the user's request and the conversation history and decides what to do next.
    # The model replies in the default JSON reply format, one action per turn.
    planner = ReActPlanner(llm, tool_registry)

    # modify the default role a bit:
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are an expert mathematical calculator. Your job it is to perform mathematical calculations.\n"
        "You reason step-by-step to determine the best course of action. If a user's request requires "
        "multiple steps or tools, you must break it down and execute them sequentially. You must follow the strict formatting rules that follow..."
    )

    # --- Step 3: Create the Agent ---
    # Now we assemble all the pieces into a complete agent. The SimpleAgent
    # class ties everything together into a functional unit.
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        max_steps=10,  # We give it a limit to prevent it from running forever.
    )
    # Observability: the agent publishes a typed event after every tool call.
    # Subscribing to it shows each calculator call live.
    agent.events.subscribe(ToolCallPostEvent, on_tool_call)
    print("Agent successfully created. You can now chat with the agent.")
    print(
        "Try asking it a math problem, like 'What is 45 * 11?' or 'What is the result of 1024 divided by 256?'. Type 'exit' to quit."
    )

    # --- Step 4: Run the Interaction Loop ---
    # This loop allows you to have a continuous conversation with the agent.
    while True:
        try:
            user_input = input("\nYou: ")
            if user_input.lower() in ["exit", "quit"]:
                print("Agent: Goodbye!")
                break

            # This is the main call. The agent takes the input and runs its
            # entire Reason-Act loop to come up with a response.
            agent_response = await agent.arun(user_input)
            print(f"Agent: {agent_response}")

        except (EOFError, KeyboardInterrupt):
            # End of piped input or Ctrl-C: the session is over.
            print("\nAgent: Exiting...")
            break


if __name__ == "__main__":
    asyncio.run(main())
