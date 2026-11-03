# <NOT_REVIEWED>
"""
Check a tool you wrote with the tool conformance suite, then use it in an agent.

Overview:
    The demo writes a small unit-conversion tool and runs the suite on it and
    on a broken twin that returns an error string instead of raising
    ToolInvocationError. It then gives the working tool to a SimpleAgent and
    asks a question that needs it.

Teaches:
    - ToolCase: how to make the tool, its example input, failing input and
        settings for one tool's checks
    - check_conformance: the one async entry of every conformance suite,
        awaited inside the demo's event loop; it runs every check on a fresh
        tool and returns a report, and it never raises
    - ToolInvocationError: the typed way a tool reports a failure

You will see:
    A conforming report, then the twin's report with its failures, then the
    agent's answer and the conversions the tool logged while it ran.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/conformance/demo_tool_conformance.py
"""

import asyncio
import os
import tempfile
from pathlib import Path

from pydantic import BaseModel, Field

from fairlib import (
    AbstractTool,
    ChatModel,
    ConformanceReport,
    HuggingFaceAdapter,
    LocalWorkspace,
    ReActPlanner,
    RoleDefinition,
    SecurityManager,
    SideEffect,
    SimpleAgent,
    TextResult,
    ToolCallContext,
    ToolCase,
    ToolExecutor,
    ToolInvocationError,
    ToolOutput,
    ToolRegistry,
    WorkingMemory,
    check_conformance,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

_FACTORS_TO_METERS = {
    "m": 1.0,
    "km": 1000.0,
    "mi": 1609.344,
    "ft": 0.3048,
    "nmi": 1852.0,
}

# A tiny usage log the tool appends to on every call. The case's reset hook
# clears it before each call the suite makes, the way a mutating tool's hook
# would put its example's target back; after the agent run it shows the
# conversions the agent actually asked for.
_CONVERSION_LOG: list = []

# The security manager the tool's dispatch meets, in the suite and in the
# agent alike. The tool declares no isolation level, so it runs in-process
# with this manager bound, and the executor screens each input through it.
SECURITY_MANAGER = SecurityManager(LocalWorkspace())


def reset_conversion_log() -> None:
    _CONVERSION_LOG.clear()


class ConvertInput(BaseModel):
    """A length to convert between units."""

    value: float = Field(description="The quantity to convert.")
    from_unit: str = Field(description="The unit of value: m, km, mi, ft, or nmi.")
    to_unit: str = Field(description="The unit to convert into: m, km, mi, ft, or nmi.")


class UnitConverterTool(AbstractTool):
    """Convert a length between metric, imperial, and nautical units."""

    name = "convert_length"
    description = "Convert a length between m, km, mi, ft, and nmi."
    input_schema = ConvertInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: ConvertInput, context: ToolCallContext
    ) -> ToolOutput:
        try:
            meters = tool_input.value * _FACTORS_TO_METERS[tool_input.from_unit]
            converted = meters / _FACTORS_TO_METERS[tool_input.to_unit]
        except KeyError as exc:
            raise ToolInvocationError(
                f"Unknown unit {exc.args[0]!r}; use one of m, km, mi, ft, nmi.",
                tool_name=self.name,
            ) from exc
        _CONVERSION_LOG.append(f"{tool_input.from_unit}->{tool_input.to_unit}")
        return TextResult(
            result=(
                f"{tool_input.value} {tool_input.from_unit} is {converted:.4f} "
                f"{tool_input.to_unit} ({meters:.1f} m; factors from the SI table)"
            )
        )


class ErrorStringConverterTool(UnitConverterTool):
    """The same tool with the classic mistake: an error string instead of a typed error."""

    name = "convert_length_broken"

    async def acall(
        self, tool_input: ConvertInput, context: ToolCallContext
    ) -> ToolOutput:
        if tool_input.from_unit not in _FACTORS_TO_METERS:
            return TextResult(result=f"Error: unknown unit {tool_input.from_unit}")
        return await super().acall(tool_input, context)


def build_case(tool_class: type[AbstractTool], watched: Path, name: str) -> ToolCase:
    """Every field of ToolCase, set for one tool.

    How to make a fresh tool for each check, the example input as a planner
    sends it and the fragment its observation must contain, a failing input
    the tool must refuse on the typed channel, inputs the executor runs at
    once that must each get their own answer, a directory this READ_ONLY
    tool must leave untouched, the reset hook, a wall-clock bound on each
    call, the name the report header carries, and the security manager the
    tool's dispatch meets.
    """
    return ToolCase(
        make=tool_class,
        example_input={"value": 26.2, "from_unit": "mi", "to_unit": "km"},
        expected_fragment="42.1648 km",
        failing_input={"value": 1, "from_unit": "furlong", "to_unit": "km"},
        parallel_inputs=(
            {"value": 1, "from_unit": "mi", "to_unit": "km"},
            {"value": 1, "from_unit": "ft", "to_unit": "m"},
            {"value": 1, "from_unit": "nmi", "to_unit": "km"},
        ),
        watched_root=watched,
        reset=reset_conversion_log,
        timeout_seconds=5.0,
        name=name,
        security_manager=SECURITY_MANAGER,
    )


def print_report(report: ConformanceReport) -> None:
    print(report.render())
    if report.not_observed:
        print(
            "(not_observed means the suite could not see that property on this "
            "example; such a line is never a pass)"
        )
    print()


def build_agent() -> SimpleAgent:
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 512}
    )
    registry = ToolRegistry()
    registry.register_tool(UnitConverterTool())
    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a navigation assistant. You cannot convert units yourself: for "
        "any unit conversion you MUST call the convert_length tool first, then "
        "give the figure it returned as your final answer."
    )
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry, security_manager=SECURITY_MANAGER),
        memory=WorkingMemory(),
        max_steps=6,
    )


async def main() -> None:
    print("=" * 70)
    print("FAIR-LLM: Tool Conformance Suite Demo")
    print("=" * 70)
    with tempfile.TemporaryDirectory(prefix="conformance_watched_") as watched:
        print("\n--- A conforming tool ---")
        case = build_case(
            UnitConverterTool, Path(watched), name="unit_converter (capstone build)"
        )
        print_report(await check_conformance(case))
        print("--- The same tool returning an error string instead of raising ---")
        case = build_case(
            ErrorStringConverterTool,
            Path(watched),
            name="unit_converter (error-string twin)",
        )
        print_report(await check_conformance(case))

    print("--- The conforming tool inside a real agent ---")
    reset_conversion_log()
    agent = build_agent()
    question = "How many kilometers is a 26.2 mile marathon?"
    print(f"You: {question}")
    print(f"Agent: {await agent.arun(question)}")
    print(f"Conversions the tool logged for the agent: {_CONVERSION_LOG}")


if __name__ == "__main__":
    asyncio.run(main())
