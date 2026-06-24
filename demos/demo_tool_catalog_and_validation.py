# demo_tool_catalog_and_validation.py

"""
Auto-generated tool catalog and input validation before dispatch.

A tool declares its input as a Pydantic schema. From that one declaration two
things follow automatically, with no hand-written tool signatures to drift:

  1. The catalog the model reads is generated from the schema - every field, its
     type, whether it is required, and its description. This demo prints that
     catalog so you can see it is the schema, rendered.
  2. The executor validates the model's tool_input against the same schema before
     the tool runs. A call that does not fit the schema is rejected as a typed
     ToolInputValidationError, before any tool code executes. This demo shows one
     such rejection directly.

Between the two, the agent then runs end to end: it reads the generated catalog,
calls a three-field tool correctly, and answers. The prompt the model sees and
the schema the executor enforces come from the same source, so they cannot
disagree.

This is an end-to-end agent run on a local model. Run:
    python demos/demo_tool_catalog_and_validation.py
"""

import asyncio

from pydantic import BaseModel, Field

from fairlib import (
    HuggingFaceAdapter,
    SimpleAgent,
    SimpleReActPlanner,
    ToolExecutor,
    ToolInputValidationError,
    ToolRegistry,
    WorkingMemory,
)
from fairlib.core.interfaces.tools import AbstractTool, SideEffect, TextResult, ToolOutput
from fairlib.core.prompts import PromptBuilder

MODEL_NAME = "Qwen/Qwen2.5-14B-Instruct"

# A tiny fixed rate table so the tool is deterministic and offline.
_RATES = {
    ("USD", "EUR"): 0.92,
    ("USD", "JPY"): 157.0,
    ("EUR", "USD"): 1.09,
    ("EUR", "JPY"): 170.0,
}


class CurrencyConvertInput(BaseModel):
    """A three-field input - the catalog the model reads is generated from this."""

    amount: float = Field(description="The amount of money to convert.")
    from_currency: str = Field(description="Three-letter source currency code, e.g. USD.")
    to_currency: str = Field(description="Three-letter target currency code, e.g. EUR.")


class CurrencyConvertTool(AbstractTool):
    name = "currency_convert"
    description = "Convert an amount of money from one currency to another."
    input_schema = CurrencyConvertInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: CurrencyConvertInput) -> ToolOutput:
        rate = _RATES.get((tool_input.from_currency.upper(), tool_input.to_currency.upper()))
        if rate is None:
            return TextResult(result=f"No rate for {tool_input.from_currency}->{tool_input.to_currency}.")
        converted = tool_input.amount * rate
        return TextResult(
            result=f"{tool_input.amount} {tool_input.from_currency.upper()} = "
            f"{converted:.2f} {tool_input.to_currency.upper()}"
        )


QUESTION = "How much is 250 US dollars in Japanese yen? Use the conversion tool, then state the amount."


def show_generated_catalog(registry: ToolRegistry) -> None:
    """Print the tool catalog the model will receive, generated from the schema."""
    builder = PromptBuilder()
    builder.add_tool_registry(registry)
    print("=== Auto-generated tool catalog (this is the schema, rendered) ===")
    print(builder.render_tool_catalog())
    print()


async def show_validation_rejection(registry: ToolRegistry) -> None:
    """Show a malformed call rejected before the tool runs."""
    executor = ToolExecutor(registry)
    bad_input = {"amount": "not-a-number", "from_currency": "USD", "to_currency": "EUR"}
    print("=== Validation before dispatch ===")
    print(f"Calling currency_convert with a bad amount: {bad_input}")
    try:
        await executor.aexecute("currency_convert", bad_input)
    except ToolInputValidationError as exc:
        print(f"Rejected before the tool ran -> ToolInputValidationError: {exc}")
    print()


async def main() -> None:
    registry = ToolRegistry()
    registry.register_tool(CurrencyConvertTool())

    show_generated_catalog(registry)
    await show_validation_rejection(registry)

    print(f"Loading {MODEL_NAME} via the HuggingFaceAdapter (first run downloads weights)...")
    llm = HuggingFaceAdapter(MODEL_NAME, max_new_tokens=512)

    executor = ToolExecutor(registry)
    planner = SimpleReActPlanner(llm, registry)

    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        memory=WorkingMemory(),
        max_steps=8,
    )

    print("=" * 60)
    print(f"Question:\n  {QUESTION}\n")
    print("Running the agent (it learns the tool's fields from the generated catalog)...\n")
    answer = await agent.arun(QUESTION)
    print("Agent answer:")
    print(answer)
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
