# core/interfaces/tools.py
"""
This module defines the abstract base classes for Tools and Tool Registries.

A tool is the framework's effector: the unit that lets an agent act on the
world. The contract here is typed end to end. A tool declares a Pydantic
input schema and output schema, the class of side effect it has, and the
capability it needs. Tools implement a single async call method that takes
a validated input model and returns a typed output. Tools never parse raw
strings themselves and never hand-format error strings.
"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple, Type, TypeVar, Union, cast

from pydantic import BaseModel

from fairlib.core.errors import (
    AmbiguousToolError,
    ConfigurationError,
    ToolInvocationError,
    ToolNotFoundError,
)
from fairlib.core.message import FINAL_ANSWER_TOOL


class SideEffect(str, Enum):
    """The class of side effect a tool has, used to decide how to dispatch it.

    A tool declares exactly one value: the most restrictive that applies. The
    value is the dispatch-safety summary, not an enumeration of everything the
    tool touches (which resources it reaches is the domain of
    required_capability). READ_ONLY and EXTERNAL_READ are safe to run in
    parallel; only READ_ONLY may be cached. MUTATING and EXTERNAL are both
    run sequentially and never cached; they differ only in whether the effect
    lands on local state or on a remote/non-deterministic service, which
    informs capability and security reasoning rather than dispatch.
    EXTERNAL_READ reaches the network like EXTERNAL but is idempotent, so
    independent reads may run concurrently when policy allows. Session-stateful
    device tools (for example a PLC connection that mutates remote state across
    calls) should use EXTERNAL, not EXTERNAL_READ, even when individual calls look
    like reads.

    The rule for picking a value: if the tool mutates local state at all it is
    MUTATING; otherwise if it reaches outward and is idempotent read-only it
    is EXTERNAL_READ; otherwise if it only reaches outward (network, an LLM,
    an external service) it is EXTERNAL; otherwise it is READ_ONLY.

    Parallel dispatch is cooperative: the executor gathers a READ_ONLY or
    EXTERNAL_READ group on one event loop, so an acall that blocks (time.sleep,
    subprocess calls, synchronous HTTP or file I/O) holds the loop and the
    group degrades to sequential cost with no error and no event to say so -
    the scheduling event still reports the group as concurrent. A tool whose
    body blocks must hand the blocking work to a thread (asyncio.to_thread)
    to actually run in parallel with its siblings.
    """

    READ_ONLY = "read_only"
    MUTATING = "mutating"
    EXTERNAL = "external"
    EXTERNAL_READ = "external_read"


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
    rendering is the text verbatim.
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


# Distinct marker: tool verified to make no agent-side TCP connections (stdio MCP).
VERIFIED_NO_AGENT_SIDE_EGRESS = object()


def is_verified_no_agent_side_egress(egress: object) -> bool:
    """True when egress is the verified-no-TCP sentinel (not an empty sequence)."""
    return egress is VERIFIED_NO_AGENT_SIDE_EGRESS


def validate_network_egress_declaration(
    egress: Optional[Union[Sequence[Tuple[str, int]], object]],
    *,
    tool_name: str,
) -> None:
    """Validate a tool's network_egress class attribute at registration time."""
    if egress is None or is_verified_no_agent_side_egress(egress):
        return
    if not isinstance(egress, (list, tuple)):
        raise ConfigurationError(
            f"Tool '{tool_name}' network_egress must be a sequence of "
            f"(host, port) pairs, got {type(egress).__name__}"
        )
    if len(egress) == 0:
        raise ConfigurationError(
            f"Tool '{tool_name}' network_egress must not be empty; use "
            f"VERIFIED_NO_AGENT_SIDE_EGRESS for verified no agent-side TCP."
        )
    for idx, item in enumerate(egress):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ConfigurationError(
                f"Tool '{tool_name}' network_egress[{idx}] must be "
                f"(host: str, port: int); expected Sequence[Tuple[str, int]]"
            )
        host, port = item
        if (
            not isinstance(host, str)
            or not isinstance(port, int)
            or isinstance(port, bool)
        ):
            raise ConfigurationError(
                f"Tool '{tool_name}' network_egress[{idx}] must be "
                f"(host: str, port: int)"
            )
        if not (0 <= port <= 65535):
            raise ConfigurationError(
                f"Tool '{tool_name}' network_egress[{idx}] port must be "
                f"in range 0..65535, got {port}"
            )


class AbstractTool(ABC):
    """The abstract base class for all tools.

    A concrete tool declares the six contract attributes below as class
    attributes (a tool whose schema is fixed) or sets them per instance (a
    tool that is built dynamically, such as one adapting an MCP server's
    schema), and implements acall. The executor is the only caller of acall
    in production; it passes a validated instance of input_schema and
    renders the returned output, so a tool never sees a raw string and never
    returns one.
    """

    name: str
    description: str
    input_schema: Type[BaseModel]
    output_schema: Type[ToolOutput]
    side_effect: SideEffect
    required_capability: Optional[str] = None
    # True when acall may open outbound network connections (independent of
    # side_effect dispatch class). Local MUTATING tools stay False. When False,
    # the executor skips network egress enforcement for this tool entirely.
    reaches_network: bool = False
    # Declared outbound targets for network-reaching tools (any side_effect
    # class, including MUTATING when the tool opens sockets). The executor
    # validates these tuples against the security manager before dispatch;
    # tools must call validate_network_egress again inside acall for
    # input-derived hosts. Use VERIFIED_NO_AGENT_SIDE_EGRESS for stdio MCP.
    network_egress: Optional[Union[Sequence[Tuple[str, int]], object]] = None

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

        Note:
            The executor wraps untyped exceptions into ToolInvocationError on
            the agent path. Direct acall() calls in unit tests see raw
            exceptions. Use ToolExecutor for the full production contract
            (input validation, security scans, egress checks). When
            reaches_network is False the executor skips static egress
            enforcement entirely; acall() behavior is unchanged. Tools that
            open sockets at runtime must call security_manager.validate_network_egress
            inside acall for input-derived hosts. invoke() adds only typed-error
            wrapping for test convenience.
        """
        ...

    async def invoke(self, tool_input: BaseModel) -> ToolOutput:
        """Run acall with a subset of the executor dispatch contract.

        Use case: unit tests and tool authoring where you want typed
        ToolInvocationError wrapping without standing up a full ToolExecutor,
        security manager, or event bus. Example: assert that a stub tool's
        ValueError becomes ToolInvocationError via invoke(), while acall()
        would propagate the raw exception.

        This is a test and authoring convenience, not the production dispatch
        path. Use ToolExecutor (or the agent loop) for real tool calls.

        Compared to ToolExecutor.aexecute, invoke skips input normalization,
        security-manager input scans, network egress enforcement (when
        reaches_network is False the tool is exempt from egress checks), and
        event emission. It does apply ToolInvocationError.wrap and the ToolOutput
        isinstance guard below.
        """
        try:
            result = await self.acall(tool_input)
        except ToolInvocationError:
            raise
        except Exception as exc:
            raise ToolInvocationError.wrap(self.name, exc) from exc
        if not isinstance(result, ToolOutput):
            raise ToolInvocationError(
                f"Tool '{self.name}' returned non-ToolOutput: {type(result).__name__}",
                tool_name=self.name,
                raw_output=str(result),
            )
        return result


_T = TypeVar("_T", bound=AbstractTool)


class AbstractToolRegistry(ABC):
    """An interface for a class that manages a collection of tools.

    The contract a concrete registry must implement is small: register a tool,
    and expose every registered tool as a name-to-tool mapping. Name is the key
    the planner dispatches on - the LLM emits a tool name - so get_all_tools and
    get_by_name are the name-keyed surface. On top of that minimal contract this
    base provides type-safe lookup: get and try_get resolve a tool by its class
    and return a correctly-typed result, so wiring code resolves a tool by class
    and a rename surfaces at the type checker rather than as a runtime miss.

    Reserved tool names: final_answer (FINAL_ANSWER_TOOL) is the planner
    final-answer sentinel and must not be registered as a tool. register_tool
    enforces that on every concrete registry via the template method below.
    """

    def _validate_tool_name(self, tool: AbstractTool) -> None:
        """Reject tools with missing, empty, or reserved names."""
        name = getattr(tool, "name", None)
        if not isinstance(name, str) or not name.strip():
            raise ConfigurationError("Tool must have a non-empty str name.")
        if name.strip().lower() == FINAL_ANSWER_TOOL:
            raise ConfigurationError(
                f"Tool name {name!r} is reserved; it shadows the planner "
                f"final-answer sentinel {FINAL_ANSWER_TOOL!r}."
            )

    def register_tool(self, tool: AbstractTool) -> None:
        """Add a tool to the registry, keyed by its name."""
        self._validate_tool_name(tool)
        self._register_tool(tool)

    @abstractmethod
    def _register_tool(self, tool: AbstractTool) -> None:
        """Store tool after name validation (subclass hook)."""
        ...

    @abstractmethod
    def get_all_tools(self) -> Dict[str, AbstractTool]:
        """Return all registered tools as a name-to-tool mapping."""
        ...

    def _match_by_type(self, tool_type: Type[_T]) -> List[_T]:
        """Return every registered tool that is an instance of tool_type.

        Shared resolver for get and try_get. Raises on ambiguity here so both
        getters reject a non-unique type identically; the two differ only in
        how they treat zero matches. Tool names may be empty on a registry that
        does not enforce them, so the ambiguity message sorts on a non-None key.
        """
        matches = [t for t in self.get_all_tools().values() if isinstance(t, tool_type)]
        if len(matches) > 1:
            names = ", ".join(sorted(t.name or "" for t in matches))
            raise AmbiguousToolError(
                f"{len(matches)} registered tools are instances of "
                f"{tool_type.__name__} ({names}); look up by name instead."
            )
        return [cast(_T, t) for t in matches]

    def get(self, tool_type: Type[_T]) -> _T:
        """Return the single registered tool that is an instance of tool_type.

        Type-safe lookup for wiring code: the result is typed as tool_type, so
        a rename surfaces at the type checker rather than as a runtime miss.

        Raises:
            ToolNotFoundError: no registered tool is an instance of tool_type.
            AmbiguousToolError: more than one is; tool_type is not a unique key,
                so look the tool up by name instead.
        """
        matches = self._match_by_type(tool_type)
        if not matches:
            raise ToolNotFoundError(
                f"No registered tool is an instance of {tool_type.__name__}."
            )
        return matches[0]

    def try_get(self, tool_type: Type[_T]) -> Optional[_T]:
        """Like get, but return None when no tool matches tool_type.

        Still raises AmbiguousToolError when more than one matches: an ambiguous
        type is a wiring error regardless of whether the caller treated absence
        as optional.
        """
        matches = self._match_by_type(tool_type)
        return matches[0] if matches else None

    def get_by_name(self, name: str) -> AbstractTool:
        """Return the registered tool with this name.

        The name-keyed lookup the planner dispatches on. Raises rather than
        returning None so a missing tool is a typed failure on the same channel
        as the type-safe getters.

        Raises:
            ToolNotFoundError: no tool is registered under name.
        """
        tool = self.get_all_tools().get(name)
        if tool is None:
            raise ToolNotFoundError(f"No tool is registered under the name '{name}'.")
        return tool
