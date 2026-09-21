# demo_model_manager.py
"""
Settings aliases in, ready chat models out — without naming a provider.

Story: you have two local models registered under short aliases in settings.
Application code should not import OpenAIAdapter / OllamaAdapter / … or care
which provider backs each alias. ``ModelManager`` is that seam: list what is
configured, resolve an alias to a chat model, reuse the cached instance on the
next lookup, and refuse a bad ``model_type`` with ``ConfigurationError``.

This demo walks that story for two installed local aliases:

  1. list_models() — inventory from settings
  2. get_model(alias) — first resolve (build + cache)
  3. run a tiny no-tool agent against that chat model
  4. get_model(alias) again — same object (cache hit)
  5. get_model(alias, model_type="bogus") — teaching refusal
  6. repeat resolve + agent for the second alias

Invoke (exactly two aliases, matching your settings)::

    python demos/demo_model_manager.py local_a local_b
"""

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
    if len(model_ids) != 2:
        raise ConfigurationError("Provide exactly two installed local model ids.")

    manager = ModelManager()

    print("=== 1. What is configured? (list_models) ===")
    configured = manager.list_models()
    for model_id in configured:
        print(f"- {model_id}")
    for model_id in model_ids:
        if model_id not in configured:
            raise ConfigurationError(
                f"{model_id!r} is not in settings.models; pick aliases from the list above."
            )

    prompt = (
        "Answer now with tool_name: final_answer and a one-sentence tool_input "
        "about why apps should ask for model aliases instead of provider classes."
    )

    for step, model_id in enumerate(model_ids, start=1):
        print(f"\n=== 2.{step} Resolve chat model {model_id!r} (get_model) ===")
        model = manager.get_model(model_id)
        if not isinstance(model, AbstractChatModel):
            raise ConfigurationError(f"{model_id!r} is not a chat model.")
        print(f"adapter type: {type(model).__name__}")

        print(f"\n=== 3.{step} Ask the agent via that alias ===")
        print(await _agent(model).arun(prompt))

        print(f"\n=== 4.{step} Resolve {model_id!r} again (cache reuse) ===")
        again = manager.get_model(model_id)
        print(f"same instance: {again is model}")

    print("\n=== 5. Refuse an unknown model_type ===")
    try:
        manager.get_model(model_ids[0], model_type="bogus")
    except ConfigurationError as exc:
        print(f"ConfigurationError: {exc}")
    else:
        raise ConfigurationError("expected ConfigurationError for model_type='bogus'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Story demo for ModelManager: list aliases, resolve chat models, "
            "show cache reuse, and teach ConfigurationError on bad model_type."
        )
    )
    parser.add_argument(
        "model_ids",
        nargs=2,
        metavar="ALIAS",
        help="two installed local model aliases from settings.models",
    )
    args = parser.parse_args()
    asyncio.run(main(args.model_ids))
