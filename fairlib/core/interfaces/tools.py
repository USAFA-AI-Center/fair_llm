# <REVIEWED_APPROVED>
# fairlib/core/interfaces/tools.py
"""The tool contract, AbstractTool: the typed unit that lets an agent act."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence, Tuple, Type, Union

from pydantic import BaseModel

from fairlib.core.sandbox import IsolationLevel, JsonValue, PathGrants
from fairlib.core.types import (
    SideEffect,
    Taint,
    ToolCallContext,
    ToolOutput,
    ToolRunContext,
)

if TYPE_CHECKING:
    from fairlib.core.event_bus import AgentEventBus


class AbstractTool(ABC):
    """The base of every tool: declare the attributes below and implement acall.

    Declare them on the class, or per instance for a tool built at run time, such as one
    adapting an MCP server's schema. ToolRegistry refuses, with ConfigurationError, a
    tool missing name, description, input_schema, output_schema or side_effect, holding
    a declaration below of another kind, or whose name is final_answer or is not one
    line with no surrounding whitespace and no lone surrogate (inner spaces and colons
    are legal). input_schema is a BaseModel with named fields, not a RootModel, in the
    grammar fairlib.core.tool_input_schema states; its JSON Schema declares every key
    the tool takes, and registration refuses any other shape, naming the class, the
    field and the construct. A class an agent document names is built as cls(), so it
    takes no required argument.
    """

    name: str
    description: str
    input_schema: Type[BaseModel]
    output_schema: Type[ToolOutput]
    side_effect: SideEffect
    required_capability: Optional[str] = None
    # True when acall may open outbound connections, whatever its side_effect; with
    # an egress allowlist configured, True with no network_egress is refused.
    reaches_network: bool = False
    # The (host, port) targets acall connects to, each checked against the security
    # manager before dispatch whatever reaches_network says (the declaration, never
    # a host the input names), or VERIFIED_NO_AGENT_SIDE_EGRESS for a tool that
    # opens no TCP connection on the agent's side, as stdio MCP does not.
    network_egress: Optional[Union[Sequence[Tuple[str, int]], object]] = None
    # Where a dispatch under a security manager runs acall. None: in-process unless
    # limits.compute.tools bounds the tool. BOUNDED: in a bounded child once compute
    # bounds are configured. ISOLATED: always in an isolated child, which reaches
    # only path_grants, so its module imports only what the child may read (keep
    # code the child never runs, such as a check_conformance call, elsewhere). A
    # tool reaching the network declares none; an instance may raise its class's
    # level, never lower it, or the executor refuses it. A tool whose level the
    # manager's workspace does not reach is refused with SandboxUnavailableError
    # when it first shows in a run. What acall prints in a child goes to the run's
    # stderr, which no observation shows: return what the model reads.
    isolation: Optional[IsolationLevel] = None
    # The isolation of the commands acall runs through context.workspace.exec,
    # declared on the class; with None, the default, the tool cannot call exec. At
    # ISOLATED it declares each program in executables and each path in path_grants,
    # and not isolation too, or its commands never run. Registration refuses one an
    # instance holds or a property computes; a level the workspace does not reach
    # is refused as isolation is.
    exec_isolation: Optional[IsolationLevel] = None
    # True when acall reads this host's files itself: it then runs only on a
    # workspace whose Isolation.fairlib_inside is True, as isolation or path_grants do.
    reads_host: bool = False
    # How far the text of this tool's results can be trusted, a Taint on the class
    # (registration refuses an instance's or a property's): Taint.CLEAN only when it
    # holds nothing but the model's own text and what the tool computed.
    output_taint: Taint = Taint.UNTRUSTED
    # Every media type output.media() can return, as non-empty str. The executor
    # fails a call returning another, and an agent refuses, before any model call,
    # a type its model's input_media does not name.
    output_media: frozenset[str] = frozenset()
    # Bare names, never paths, of the programs an ISOLATED child may execute beyond
    # the interpreter, a script's first interpreter too (#!/usr/bin/env X needs env
    # and X). Each is a grant of the program's file, not a bound on what it runs,
    # and must resolve on the backend's host to an executable file it may grant,
    # or the run is refused before it starts, naming it. Below Landlock ABI 6
    # a tool may be unable to signal a program it starts, so the bound on one is the
    # dispatch wall clock (limits.compute.tools.<name>.wall_seconds).
    executables: Tuple[str, ...] = ()
    # Every host path an ISOLATED run needs (PathGrants); only a MUTATING tool
    # declares a write path. With no capability bag a run reaches what is declared,
    # under a bag the intersection with its path prefixes; a MUTATING tool declaring
    # none writes every path the bag grants, and with no bag none. A path that does
    # not exist, passes a link, or is the root, the interpreter or the fairlib
    # package is refused before a run starts.
    path_grants: Optional[PathGrants] = None

    def bounded_construction(self) -> Mapping[str, JsonValue]:
        """Return the keyword arguments that rebuild this tool in a bounded child.

        It does no I/O: the child constructs the tool's class again from this plain
        JSON, so a tool whose constructor takes no arguments keeps the default,
        empty. A tool with constructor parameters returns the values reproducing
        this instance (a rooted file tool returns its root); a required parameter
        with no value here is refused before any child starts.
        """
        return {}

    def bind_event_bus(self, events: Optional["AgentEventBus"]) -> None:
        """Route this tool's own events to events; None detaches them.

        Called as a run first reads the tool, it replaces any bus, does no I/O and binds
        none to a model, whose calls reach the run's bus. The default does nothing.
        """

    async def on_run_start(self, context: ToolRunContext) -> None:
        """Start the state this tool keeps per run; the default does nothing.

        Awaited once per tool instance per run id, when the instance first becomes
        visible under that id; a new executor or process fires it again, so a tool
        that keeps runs apart keys its state by context.run_id. It runs in the
        parent under no isolation, egress check or bound. A FairlibError propagates,
        any other failure is a ToolInvocationError naming the tool, and either fails
        the run, or the call whose dispatch started the tool.
        """

    async def run_state(self) -> JsonValue:
        """Return this tool's per-run state as JSON; the default returns None.

        It is awaited after each tool step a top-level run commits and when the
        run pauses, so what it returns is the state as of that step.
        """

    async def restore_run_state(self, state: JsonValue) -> None:
        """Take back a state this tool's run_state returned; the default ignores it.

        It is awaited when a run resumes, after a pause or a crash, with the
        latest state saved, once on_run_start has run for the run's id.
        """

    @abstractmethod
    async def acall(self, tool_input: Any, context: ToolCallContext) -> ToolOutput:
        """Run the tool on a validated input_schema instance; return an output_schema's.

        tool_input is declared Any so a tool annotates its own schema. Run a program
        only through context.workspace, as the conformance suite checks, and keep
        nothing of context past the call. Any other result is refused with
        ToolInvocationError; raise ToolInvocationError when the tool cannot finish,
        never an error string, or InputRequired to ask a person, refused in a bounded
        child and a failed call in a delegated run. A CapabilityAttenuationError or
        ConfigurationError passes, ending the run.
        """
