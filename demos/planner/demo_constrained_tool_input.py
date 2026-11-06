# <NOT_REVIEWED>
"""
Constrained decoding: the model can only write an action the tool schemas allow.

Overview:
    One tool, convert_temperature, declares its input as a Pydantic model.
    On an Ollama route and a Hugging Face route the demo runs one planner
    step by hand, then the full agent. A contrast run on the Hugging Face
    route turns constrained decoding off. A last run gives the tool's input
    field a vendor annotation keyword the route's schema dialect cannot
    express, so the planner declines to constrain the call and says why.

Teaches:
    - ReActPlanner(constrained_decoding=True): sends an action schema built
        from every tool's input_schema with each call, when the model declares
        the response_schema generation option
    - ModelRequestEvent.response_schema_digest: set when a call carried a
        schema
    - ConstrainedDecodingDeclinedEvent: a tool schema the model cannot
        express sends the call down the text path, with the model's reason

You will see:
    Per route: the schema digest the call carried, the raw reply (one JSON
    object), the executor accepting the tool input, and the final answer.
    In the contrast run no schema is carried and the model writes the
    key-value text shape. In the last run each model call declines, naming
    the keyword and where it sits, and no call carries the schema.

Prerequisites:
    - Packages: pip install "fair-llm[grammar]"
    - Hardware: a GPU with about 16 GB (for the Hugging Face model)
    - Services: Ollama on localhost:11434
    - Models: qwen2.5:14b (Ollama) and qwen25-7b (Hugging Face); set
        FAIR_LLM_DEMO_OLLAMA and FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/planner/demo_constrained_tool_input.py
"""

import asyncio
import os
import sys
from typing import List, Literal, Tuple

from pydantic import BaseModel, ConfigDict, Field

from fairlib import (
    AbstractTool,
    AgentEventBus,
    ChatModel,
    ConstrainedDecodingDeclinedEvent,
    FairlibError,
    FinalAnswer,
    HuggingFaceAdapter,
    Message,
    ModelRequestEvent,
    OllamaAdapter,
    ReActPlanner,
    ReplyFormat,
    RoleDefinition,
    SideEffect,
    SimpleAgent,
    TextResult,
    ToolCallContext,
    ToolCallPreEvent,
    ToolExecutor,
    ToolOutput,
    ToolRegistry,
    WorkingMemory,
)

OLLAMA_MODEL = os.environ.get("FAIR_LLM_DEMO_OLLAMA", "qwen2.5:14b")
HF_MODEL = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

QUESTION = (
    "What is 98.6 degrees Fahrenheit in Celsius? Use the convert_temperature "
    "tool, then give the result in one sentence."
)


class ConvertTemperatureInput(BaseModel):
    """A temperature and the scale it is written in."""

    model_config = ConfigDict(extra="forbid")

    value: float = Field(description="The temperature to convert.")
    unit: Literal["celsius", "fahrenheit"] = Field(
        description="The scale the value is written in."
    )


class ConvertTemperatureTool(AbstractTool):
    name = "convert_temperature"
    description = "Convert a temperature between Celsius and Fahrenheit."
    input_schema = ConvertTemperatureInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: ConvertTemperatureInput, context: ToolCallContext
    ) -> ToolOutput:
        if tool_input.unit == "fahrenheit":
            converted = (tool_input.value - 32) * 5 / 9
            return TextResult(result=f"{tool_input.value} F is {converted:.1f} C.")
        converted = tool_input.value * 9 / 5 + 32
        return TextResult(result=f"{tool_input.value} C is {converted:.1f} F.")


class LabeledTemperatureInput(ConvertTemperatureInput):
    """The same input, its value carrying a hint a form-building UI reads."""

    # x-ui-widget is a vendor annotation keyword. It constrains nothing, but
    # it is not a keyword the grammar dialect knows, so the route refuses
    # to compile the schema.
    value: float = Field(
        description="The temperature to convert.",
        json_schema_extra={"x-ui-widget": "slider"},
    )


class LabeledTemperatureTool(ConvertTemperatureTool):
    input_schema = LabeledTemperatureInput


def build_routes() -> List[Tuple[str, ChatModel]]:
    """The only place a provider is named; everything below is blind to it."""
    ollama = ChatModel(
        OllamaAdapter(model_name=OLLAMA_MODEL),
        options={"temperature": 0.0},
        timeout=300,
    )
    print(f"Loading {HF_MODEL} via HuggingFaceAdapter...")
    hf = ChatModel(
        HuggingFaceAdapter(HF_MODEL, do_sample=False), options={"max_tokens": 256}
    )
    return [("ollama", ollama), ("huggingface", hf)]


def build_parts(
    llm: ChatModel, constrained: bool, tool: AbstractTool
) -> Tuple[ReActPlanner, ToolExecutor]:
    registry = ToolRegistry()
    registry.register_tool(tool)
    # reply_format decides the text path the constrained_decoding=False run takes.
    planner = ReActPlanner(
        llm,
        registry,
        reply_format=ReplyFormat.KEY_VALUE,
        constrained_decoding=constrained,
    )
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a careful assistant. Use the convert_temperature tool for "
        "conversions, then give the result as your final answer."
    )
    return planner, ToolExecutor(registry)


async def one_step(llm: ChatModel, constrained: bool) -> None:
    """One planner step by hand: what was sent, what came back, what ran."""
    planner, executor = build_parts(llm, constrained, ConvertTemperatureTool())
    bus = AgentEventBus()
    requests: List[ModelRequestEvent] = []
    bus.subscribe(ModelRequestEvent, requests.append)
    llm.bind_event_bus(bus)
    try:
        request = Message.user(QUESTION)
        step = await planner.aplan([request], request, step=0, generation_options={})
    finally:
        llm.unbind_event_bus(bus)
    print(f"  response_schema_digest: {requests[-1].response_schema_digest}")
    print(f"  raw reply: {step.raw_text}")
    if isinstance(step, FinalAnswer):
        print(f"  the model answered without a tool call: {step.text}")
        return
    async with executor.run():
        for action in step.actions:
            try:
                observation = await executor.aexecute(
                    action.tool_name, action.tool_input
                )
                print(
                    f"  accepted: {action.tool_name} {action.tool_input!r} -> {observation}"
                )
            except FairlibError as exc:
                print(f"  refused: {type(exc).__name__}: {exc}")


async def full_run(llm: ChatModel, constrained: bool, tool: AbstractTool) -> None:
    """The same planner inside the agent loop, to the answer."""
    planner, executor = build_parts(llm, constrained, tool)
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        memory=WorkingMemory(),
        max_steps=4,
    )
    requests: List[ModelRequestEvent] = []
    calls: List[ToolCallPreEvent] = []
    declines: List[ConstrainedDecodingDeclinedEvent] = []
    agent.events.subscribe(ModelRequestEvent, requests.append)
    agent.events.subscribe(ToolCallPreEvent, calls.append)
    agent.events.subscribe(ConstrainedDecodingDeclinedEvent, declines.append)
    answer = await agent.arun(QUESTION)
    for decline in declines:
        print(
            f"  declined at step {decline.step} ({decline.provider}, "
            f"{decline.model_name}): {decline.reason}"
        )
    with_schema = sum(1 for r in requests if r.response_schema_digest is not None)
    print(f"  model calls in the run: {len(requests)}, with the schema: {with_schema}")
    for call in calls:
        print(f"  tool call: {call.tool_name} {call.tool_input!r}")
    print(f"  final answer: {answer}")


async def main() -> int:
    try:
        routes = build_routes()
    except FairlibError as exc:
        print(f"A route could not be built: {type(exc).__name__}: {exc}")
        return 1
    print(f"\nQuestion on every route: {QUESTION}")
    for name, llm in routes:
        declared = "response_schema" in llm.get_model_capabilities().generation_options
        print(f"\n=== {name}: constrained (declares response_schema: {declared}) ===")
        await one_step(llm, constrained=True)
        await full_run(llm, constrained=True, tool=ConvertTemperatureTool())

    name, llm = routes[-1]
    print(f"\n=== {name}: contrast run, constrained_decoding=False ===")
    await one_step(llm, constrained=False)
    await full_run(llm, constrained=False, tool=ConvertTemperatureTool())

    print(f"\n=== {name}: constrained, a schema keyword the route cannot express ===")
    await full_run(llm, constrained=True, tool=LabeledTemperatureTool())
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
