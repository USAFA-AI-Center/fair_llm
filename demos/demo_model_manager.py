"""List configured models and run one agent setup against two local aliases."""

import argparse
import asyncio

from fairlib import (
    ModelManager,
    SimpleAgent,
    SimpleReActPlanner,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.llm import AbstractChatModel


def _agent(model: AbstractChatModel) -> SimpleAgent:
    tools = ToolRegistry()
    return SimpleAgent(
        model,
        SimpleReActPlanner(model, tools),
        ToolExecutor(tools),
        WorkingMemory(),
        role_description=(
            "You are a concise assistant. With no tools available, return the answer "
            "directly as a final_answer turn."
        ),
    )


async def main(model_ids: list[str]) -> None:
    manager = ModelManager()
    print("Configured models:")
    for model_id in manager.list_models():
        print(f"- {model_id}")

    if len(model_ids) != 2:
        raise ConfigurationError("Provide exactly two installed local model ids.")

    prompt = (
        "Answer now with tool_name: final_answer and a one-sentence tool_input "
        "about model aliases."
    )
    for model_id in model_ids:
        model = manager.get_model(model_id)
        if not isinstance(model, AbstractChatModel):
            raise ConfigurationError(f"{model_id!r} is not a chat model.")
        print(f"\n--- {model_id} ---")
        print(await _agent(model).arun(prompt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_ids", nargs=2, help="installed local model aliases")
    args = parser.parse_args()
    asyncio.run(main(args.model_ids))
