# action/tools/base.py

from abc import ABC, abstractmethod
from enum import Enum
from typing import Dict, Optional, Type

from pydantic import BaseModel

"""
This module defines the abstract base classes for Tools and Tool Registries.

A tool is the framework's effector: the unit that lets an agent act on the
world. The contract here is typed end to end. A tool declares a Pydantic
input schema and output schema, the class of side effect it has, and the
capability it needs, and it implements a single async call method that takes
a validated input model and returns a typed output. The executor owns the
seam between the planner's raw tool_input and this typed contract: it coerces
the raw value into the input schema, awaits the call, and renders the output
back to the observation string the planner reads. Tools never parse raw
strings themselves and never hand-format error strings.
"""


class SideEffect(str, Enum):
    """The class of side effect a tool has, used to decide how to dispatch it.

    A tool declares exactly one value: the most restrictive that applies. The
    value is the dispatch-safety summary, not an enumeration of everything the
    tool touches (which resources it reaches is the domain of
    required_capability). READ_ONLY is the privileged class - it is the only
    one safe to run in parallel and to cache. MUTATING and EXTERNAL are both
    run sequentially and never cached; they differ only in whether the effect
    lands on local state or on a remote/non-deterministic service, which
    informs capability and security reasoning rather than dispatch.

    The rule for picking a value: if the tool mutates local state at all it is
    MUTATING; otherwise if it only reaches outward (network, an LLM, an
    external service) it is EXTERNAL; otherwise it is READ_ONLY.
    """
    READ_ONLY = "read_only"
    MUTATING = "mutating"
    EXTERNAL = "external"


class ToolOutput(BaseModel):
    """Base class for every tool's typed output.

    A tool returns an instance of its declared output_schema, which is a
    subclass of this. The executor turns that instance into the observation
    string by calling render(). The default rendering is the JSON form of the
    model, which is readable by the planner and round-trips for any consumer
    that wants the structured value back.
    """

    def render(self) -> str:
        """Return the observation string the planner sees for this output."""
        return self.model_dump_json()


class TextResult(ToolOutput):
    """The shared output schema for a tool whose result is plain text.

    Reused by every tool that has no structured output to declare, so a
    trivially-textual tool does not invent a one-field schema of its own. Its
    rendering is the text verbatim, so the observation is byte-identical to
    what a string-returning tool produced before the typed contract.
    """
    result: str

    def render(self) -> str:
        return self.result


class StringInput(BaseModel):
    """The shared input schema for a tool that takes a single string.

    Reused by every tool whose input is one free-text value, so a
    single-argument tool does not invent a one-field schema of its own.
    """
    input: str


class AbstractTool(ABC):
    """The abstract base class for all tools.

    A concrete tool declares the four contract attributes below as class
    attributes (a tool whose schema is fixed) or sets them per instance (a
    tool that is built dynamically, such as one adapting an MCP server's
    schema), and implements acall. The executor is the only caller of acall;
    it passes a validated instance of input_schema and renders the returned
    output, so a tool never sees a raw string and never returns one.
    """
    name: str
    description: str
    input_schema: Type[BaseModel]
    output_schema: Type[ToolOutput]
    side_effect: SideEffect
    required_capability: Optional[str] = None

    @abstractmethod
    async def acall(self, tool_input: BaseModel) -> ToolOutput:
        """Run the tool's logic over a validated input model.

        Args:
            tool_input: An instance of this tool's input_schema, already
                validated by the executor.

        Returns:
            An instance of this tool's output_schema. The executor renders it
            to the observation string.

        Raises:
            ToolInvocationError: when the tool cannot complete. Tools raise the
                typed error rather than returning a formatted error string, so
                the failure travels on the typed channel the agent loop reads.
        """
        ...


class AbstractToolRegistry(ABC):
    """
    An abstract interface for a class that manages a collection of tools.
    """
    @abstractmethod
    def register_tool(self, tool: AbstractTool):
        """Adds a tool to the registry."""
        pass

    @abstractmethod
    def get_tool(self, name: str) -> Optional[AbstractTool]:
        """Retrieves a single tool by its name."""
        pass

    @abstractmethod
    def get_all_tools(self) -> Dict[str, AbstractTool]:
        """Returns a dictionary of all registered tools."""
        pass
