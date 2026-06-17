"""End-to-end exercise of the typed effector contract (workplan task 6a / issue #40).

This is a DETERMINISTIC, OFFLINE demo: it needs no API keys, no models, and no network.
It drives every change the 6a branch made and prints a labelled trace of each step, so you
can run it top to bottom or set a breakpoint anywhere and step through it yourself:

    python demos/demo_typed_effector_contract.py

What it exercises, section by section:
  1. Contract sweep       - every migrated builtin tool declares the new contract (side_effect,
                            typed input/output schemas, async acall returning a ToolOutput).
  2. Registry guard       - the registry rejects a duplicate tool name (review fix).
  3. Normalize seam       - ToolExecutor._normalize_input over each input shape the planner can
                            produce: bare string, structured dict, JSON-object string, a
                            self-parsing tool, and the ambiguous case that must fail typed.
  4. Typed failure channel- a hallucinated tool, a schema mismatch, and a tool that raises all
                            arrive as a typed ToolInvocationError carrying the tool name.
  5. Side-effect classes  - one READ_ONLY, one EXTERNAL, one MUTATING tool run through the seam.
  6. Agent end to end      - a real SimpleAgent, driven by a scripted planner (no LLM), runs a
                            tool call then a final answer, proving the simplified await-aexecute
                            dispatch and render() path through the whole loop.
  7. MCP adapter           - an MCPToolAdapter synthesizes a typed input schema from a server JSON
                            schema and runs through the same executor seam, against a fake client.

The external/LLM-backed builtin tools (web search, grading, weather, data extraction) need keys
or services to RUN, so section 1 verifies their contract by introspection; the executable
sections use offline builtins plus small in-file tools that cover every code path deterministically.
"""

import asyncio
import inspect
from typing import Any, Dict, List, Tuple, Union

from pydantic import BaseModel

from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import Action, FinalAnswer, Message, Thought
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.mcp.client.mcp_tool_adapter import MCPToolAdapter

# The eleven migrated builtin tools, imported for the contract sweep (not instantiated - several
# need real dependencies like an LLM or a retriever; the contract lives on the class).
from fairlib.modules.action.tools.builtin_tools.safe_calculator import SafeCalculatorTool
from fairlib.modules.action.tools.builtin_tools.weather import WeatherTool
from fairlib.modules.action.tools.builtin_tools.web_searcher import WebSearcherTool
from fairlib.modules.action.tools.builtin_tools.data_extractor import WebDataExtractor
from fairlib.modules.action.tools.builtin_tools.final_answer import FinalAnswerTool
from fairlib.modules.action.tools.advanced_calculus_tool import AdvancedCalculusTool
from fairlib.modules.action.tools.code_execution_tool import CodeExecutionTool
from fairlib.modules.action.tools.grading_tool import GradeEssayFromRubricTool, GradeCodeFromRubricTool
from fairlib.modules.action.tools.graphing_tool import GraphingTool
from fairlib.modules.action.tools.knowledge_tool import KnowledgeBaseQueryTool

BUILTIN_TOOL_CLASSES = [
    SafeCalculatorTool, AdvancedCalculusTool, WeatherTool, KnowledgeBaseQueryTool,
    WebSearcherTool, WebDataExtractor, GradeEssayFromRubricTool, GradeCodeFromRubricTool,
    CodeExecutionTool, GraphingTool, FinalAnswerTool,
]


# --------------------------------------------------------------------------- print helpers
def banner(n: int, title: str) -> None:
    print(f"\n{'=' * 78}\n  [{n}] {title}\n{'=' * 78}")


def step(label: str, value: Any) -> None:
    print(f"  - {label}: {value}")


# --------------------------------------------------------------------------- in-file tools
# Small tools defined here (a demo is a composition root, so it may construct concrete tools).
# Together they cover every branch of the executor's normalize seam and failure handling.

class AddInput(BaseModel):
    a: int
    b: int


class AddResult(ToolOutput):
    """A structured output with a custom render() - shows a tool returning typed data, not text."""
    a: int
    b: int
    total: int

    def render(self) -> str:
        return f"{self.a} + {self.b} = {self.total}"


class AddTool(AbstractTool):
    """Two required fields: the planner must send structured input. A bare string is ambiguous."""
    name = "add"
    description = "Add two integers a and b."
    input_schema = AddInput
    output_schema = AddResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: AddInput) -> ToolOutput:
        return AddResult(a=tool_input.a, b=tool_input.b, total=tool_input.a + tool_input.b)


class EchoTool(AbstractTool):
    name = "echo"
    description = "Echo the input string."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        return TextResult(result=f"echo: {tool_input.input}")


class SelfParsingTool(AbstractTool):
    """A single-field tool that parses its own raw text - the self-parse path of the seam."""
    name = "csv_counter"
    description = "Count the comma-separated items in the raw input."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        items = [p for p in tool_input.input.split(",") if p.strip()]
        return TextResult(result=f"{len(items)} items: {items}")


class ExternalEchoTool(AbstractTool):
    name = "external_echo"
    description = "Pretend to reach an external service."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        return TextResult(result=f"[external service replied] {tool_input.input}")


class CounterTool(AbstractTool):
    """Mutates local state on every call - the MUTATING class."""
    name = "counter"
    description = "Increment and return a running counter."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.MUTATING

    def __init__(self) -> None:
        self._n = 0

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        self._n += 1
        return TextResult(result=f"counter is now {self._n}")


class BoomTool(AbstractTool):
    """Raises a bare exception inside acall - the executor must wrap it as a typed failure."""
    name = "boom"
    description = "Always fails."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        raise RuntimeError("the tool exploded")


# --------------------------------------------------------------------------- agent-loop fakes
class DummyLLM(AbstractChatModel):
    """A no-op model. The scripted planner returns canned steps, so the model is never consulted."""
    def invoke(self, messages, **kwargs): return Message(role="assistant", content="")
    async def ainvoke(self, messages, **kwargs): return Message(role="assistant", content="")
    def stream(self, messages, **kwargs): yield Message(role="assistant", content="")
    async def astream(self, messages, **kwargs):
        yield Message(role="assistant", content="")
    def get_model_capabilities(self) -> Dict[str, Any]: return {}


class ScriptedPlanner(AbstractPlanner):
    """Returns a fixed sequence of plan steps, so the agent loop is fully deterministic."""
    def __init__(self, steps: List[Union[Tuple[Thought, Action], FinalAnswer]]):
        self._steps = list(steps)

    def plan(self, history, user_input=None, **kwargs):
        return self._steps.pop(0)

    async def aplan(self, history, user_input=None, **kwargs):
        return self._steps.pop(0)

    def format_turn_for_memory(self, step) -> Message:
        if isinstance(step, FinalAnswer):
            return Message(role="assistant", content=f"Final: {step.text}")
        thought, action = step
        return Message(role="assistant",
                       content=f"Thought: {thought.text} | Action: {action.tool_name}({action.tool_input})")


# --------------------------------------------------------------------------- fake MCP client
class FakeMCPClient:
    """Stands in for a connected MCP server: records the call and returns a canned result."""
    name = "fake-mcp-server"

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        return f"server ran '{tool_name}' with {arguments}"


# =============================================================================== sections
def section_1_contract_sweep() -> None:
    banner(1, "Contract sweep - every migrated builtin tool declares the new contract")
    for cls in BUILTIN_TOOL_CLASSES:
        ok_async = inspect.iscoroutinefunction(cls.acall)
        ok_out = isinstance(cls.output_schema, type) and issubclass(cls.output_schema, ToolOutput)
        ok_in = isinstance(cls.input_schema, type) and issubclass(cls.input_schema, BaseModel)
        ok_effect = isinstance(cls.side_effect, SideEffect)
        verdict = "PASS" if (ok_async and ok_out and ok_in and ok_effect) else "FAIL"
        print(f"  [{verdict}] {cls.__name__:28} side_effect={cls.side_effect.value:9} "
              f"in={cls.input_schema.__name__:18} out={cls.output_schema.__name__:12} "
              f"async_acall={ok_async}")


def section_2_registry_guard() -> None:
    banner(2, "Registry - duplicate tool names are rejected, not silently shadowed")
    registry = ToolRegistry()
    registry.register_tool(EchoTool())
    registry.register_tool(AddTool())
    step("registered", list(registry.get_all_tools()))
    try:
        registry.register_tool(EchoTool())  # 'echo' already present
        print("  !! expected a ConfigurationError, but registration succeeded")
    except ConfigurationError as exc:
        step("duplicate 'echo' rejected", f"ConfigurationError: {exc}")


async def section_3_normalize_seam() -> None:
    banner(3, "Normalize seam - one executor, every input shape the planner can produce")
    registry = ToolRegistry()
    for tool in (SafeCalculatorTool(), AddTool(), SelfParsingTool()):
        registry.register_tool(tool)
    ex = ToolExecutor(registry)

    print("  (a) bare string -> single-field schema (wrapped into the one field)")
    step("safe_calculator <- '10 + 5 * 2'", await ex.aexecute("safe_calculator", "10 + 5 * 2"))

    print("  (b) structured dict -> multi-field schema (validated directly)")
    step("add <- {'a': 2, 'b': 3}", await ex.aexecute("add", {"a": 2, "b": 3}))

    print("  (c) JSON-object string -> parsed, then validated as the structured call")
    step("add <- '{\"a\": 4, \"b\": 5}'", await ex.aexecute("add", '{"a": 4, "b": 5}'))

    print("  (d) self-parsing single-field tool -> raw text handed through verbatim")
    step("csv_counter <- 'x, y, z'", await ex.aexecute("csv_counter", "x, y, z"))

    print("  (e) bare string -> two-required-field schema: AMBIGUOUS, must fail typed")
    try:
        await ex.aexecute("add", "7")
        print("  !! expected a ToolInvocationError")
    except ToolInvocationError as exc:
        step("add <- '7' rejected", f"ToolInvocationError(tool_name={exc.tool_name!r})")


async def section_4_typed_failures() -> None:
    banner(4, "Typed failure channel - every failure arrives as ToolInvocationError(tool_name=...)")
    registry = ToolRegistry()
    registry.register_tool(AddTool())
    registry.register_tool(BoomTool())
    ex = ToolExecutor(registry)

    for label, name, raw in [
        ("hallucinated tool name", "does_not_exist", "anything"),
        ("schema mismatch (a is not an int)", "add", {"a": "not-a-number", "b": 3}),
        ("tool raises inside acall", "boom", "go"),
    ]:
        try:
            await ex.aexecute(name, raw)
            print(f"  !! {label}: expected a ToolInvocationError")
        except ToolInvocationError as exc:
            step(label, f"ToolInvocationError(tool_name={exc.tool_name!r}): {exc}")


async def section_5_side_effects() -> None:
    banner(5, "Side-effect classes - READ_ONLY, EXTERNAL, MUTATING all run through the seam")
    registry = ToolRegistry()
    for tool in (SafeCalculatorTool(), ExternalEchoTool(), CounterTool()):
        registry.register_tool(tool)
    ex = ToolExecutor(registry)

    step("READ_ONLY  safe_calculator", await ex.aexecute("safe_calculator", "6 * 7"))
    step("EXTERNAL   external_echo", await ex.aexecute("external_echo", "ping"))
    step("MUTATING   counter (call 1)", await ex.aexecute("counter", ""))
    step("MUTATING   counter (call 2)", await ex.aexecute("counter", ""))


async def section_6_agent_end_to_end() -> None:
    banner(6, "Agent end to end - scripted planner drives a real SimpleAgent (no LLM)")
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    planner = ScriptedPlanner([
        (Thought(text="I should compute it"), Action(tool_name="safe_calculator", tool_input="6 * 7")),
        FinalAnswer(text="The answer is 42."),
    ])
    agent = SimpleAgent(
        llm=DummyLLM(),
        planner=planner,
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
    )
    result = await agent.arun("What is 6 times 7?")
    step("agent.arun(...) returned", repr(result))
    print("  memory trace (the loop, including the rendered tool observation):")
    for msg in await agent.memory.aget_history():
        print(f"      {msg.role:9} | {msg.content}")


async def section_7_mcp_adapter() -> None:
    banner(7, "MCP adapter - synthesize a typed schema from a server JSON schema, run the seam")
    tool_definition = {
        "name": "search_files",
        "description": "Search files on the server.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "glob to match"},
                "limit": {"type": "integer", "description": "max results"},
            },
            "required": ["pattern"],
        },
    }
    adapter = MCPToolAdapter(FakeMCPClient(), tool_definition, name_prefix="mcp_")
    step("adapter name", adapter.name)
    step("side_effect", adapter.side_effect.value)
    step("synthesized input_schema", adapter.input_schema.__name__)
    step("schema fields", {n: (f.annotation.__name__, "required" if f.is_required() else "optional")
                           for n, f in adapter.input_schema.model_fields.items()})

    registry = ToolRegistry()
    registry.register_tool(adapter)
    ex = ToolExecutor(registry)
    step("run via executor <- {'pattern': '*.py'}",
         await ex.aexecute("mcp_search_files", {"pattern": "*.py"}))


async def main() -> None:
    print("Typed effector contract (task 6a) - end-to-end, deterministic, no keys required.")
    section_1_contract_sweep()
    section_2_registry_guard()
    await section_3_normalize_seam()
    await section_4_typed_failures()
    await section_5_side_effects()
    await section_6_agent_end_to_end()
    await section_7_mcp_adapter()
    print(f"\n{'=' * 78}\n  Done. Every 6a surface ran above; set a breakpoint in any section to step through.\n{'=' * 78}")


if __name__ == "__main__":
    asyncio.run(main())
