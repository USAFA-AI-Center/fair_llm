"""Demo: checkpoint and resume with a full SimpleAgent/ReAct loop.

Run with:
    PYTHONPATH=. python demos/demo_checkpoint_resume.py
"""

import asyncio
import tempfile
from pathlib import Path

from demo_agentic_support import ScriptedChatModel, build_agent, react_json
from fairlib import SafeCalculatorTool, WeatherTool


def memory_contents(agent) -> list[str]:
    return [message.content for message in agent.memory.history]


async def main() -> None:
    llm = ScriptedChatModel(
        [
            react_json("safe_calculator", "10 + 5", "First calculate the requested expression."),
            react_json("final_answer", "10 + 5 = 15.", "The calculator observation answers the first turn."),
            react_json("weather", "weather in Denver", "The user asked for weather, so use the weather tool."),
            react_json("final_answer", "Denver has the demo weather observation.", "The weather observation answers the second turn."),
            react_json("safe_calculator", "20 / 4", "After rewind, answer the alternate calculation."),
            react_json("final_answer", "20 / 4 = 5.", "The calculator observation answers the resumed turn."),
        ]
    )
    agent = build_agent(llm, [SafeCalculatorTool(), WeatherTool()])

    first = await agent.arun("Calculate 10 + 5.")
    print("First result:", first)

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "agent-checkpoint.json"
        checkpoint = agent.save_state(path, metadata={"after": "first-turn"})
        print("Checkpoint history length:", checkpoint.history_length)

        await agent.arun("What is the weather in Denver?")
        print("Before rewind message count:", len(agent.memory.history))

        restored = agent.load_state(path)
        print("Restored checkpoint:", restored.to_dict())
        print("After rewind message count:", len(agent.memory.history))

        resumed = await agent.arun("Now calculate 20 / 4.")
        print("Resumed result:", resumed)
        print("Final memory contents:")
        for item in memory_contents(agent):
            print("-", item)


if __name__ == "__main__":
    asyncio.run(main())
