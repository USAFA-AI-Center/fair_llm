# <NOT_REVIEWED>
"""
The tool contracts: AbstractTool, and ToolSource for a collection of tools.

A tool is the framework's effector: the unit that lets an agent act on the
world. The contract is typed end to end. A tool declares a Pydantic input
schema and output schema, the class of side effect it has, and the
capability it needs, and implements a single async call method that takes a
validated input model and the call's context and returns a typed output. Tools
never parse raw strings themselves and never hand-format error strings.
"""

from abc import ABC, abstractmethod
from typing import (
    Any,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
)

from pydantic import BaseModel

from fairlib.core.sandbox import IsolationLevel, JsonValue, PathGrants
from fairlib.core.types import (
    SideEffect,
    Taint,
    ToolCallContext,
    ToolOutput,
    ToolRunContext,
    ToolSourceContext,
)


class AbstractTool(ABC):
    """The abstract base class for all tools.

    A concrete tool declares the contract attributes below as class
    attributes (a tool whose schema is fixed) or sets them per instance (a
    tool built dynamically, such as one adapting an MCP server's schema),
    and implements acall. The executor is the only caller of acall in
    production; it passes a validated instance of input_schema and the call's
    ToolCallContext and renders the returned output, so a tool never sees a raw
    string and never returns one. ToolRegistry refuses a tool that does not
    hold name, description, input_schema, output_schema and side_effect, or
    that holds a reaches_network, isolation, exec_isolation, reads_host,
    executables, path_grants, output_taint or output_media of another kind
    (validate_tool_declarations),
    so fairlib reads each of them as declared. A class an agent document
    names is built as cls(), so it requires no argument.

    name is the key the planner dispatches on and the text the model writes
    to call the tool: it is one line with no surrounding whitespace and holds
    no lone surrogate (UTF-8 cannot encode one). Inner spaces and colons are
    legal. final_answer is reserved. register_tool refuses a name that breaks
    any of these rules with ConfigurationError.

    input_schema is a pydantic BaseModel with named fields, not a RootModel,
    built from the tool input grammar fairlib.core.tool_input_schema states:
    models, TypedDicts and dataclasses; lists, tuples, sets, frozensets and
    deques; maps keyed by plain text or integers; JSON text fields,
    optionals, unions and tagged unions with a field discriminator, Any;
    after-validators anywhere and any validator but a plain one on a leaf
    value. Its JSON Schema as input_json_schema builds it, standard JSON
    Schema, declares every key the tool takes, at every depth: the tool
    catalog renders it, an MCP server publishes it, and the executor
    validates every input once with validate_tool_input, whose
    validation-time extra="forbid" refuses any other key before the tool
    runs. A field is written under one key, its alias or its name; a
    model, TypedDict or pydantic dataclass that declares extra="allow"
    takes other keys at its own level, and the tool decides on them; such a
    schema declares extra at every level. Registration refuses, with
    ConfigurationError naming the class, the field and the construct, any
    other shape: among them a NamedTuple, an Iterable or Sequence, a
    before, wrap or plain validator around a value with keys or items, a
    map key that is matched by a pattern, rewritten or validated, an
    AliasPath, several AliasChoices, an alias beside name reading, a level
    that reads object attributes (from_attributes=True), a level without
    its own extra in a schema that declares extra="allow", and a custom
    JSON Schema hook.
    """

    name: str
    description: str
    input_schema: Type[BaseModel]
    output_schema: Type[ToolOutput]
    side_effect: SideEffect
    required_capability: Optional[str] = None
    # True when acall may open outbound network connections, independent of
    # the side_effect dispatch class. The declared network_egress tuples are
    # checked before dispatch whatever reaches_network says; reaches_network
    # True with no declaration is refused while an allowlist is configured.
    reaches_network: bool = False
    # Declared outbound targets for network-reaching tools. The executor
    # validates each declared (host, port) against the security manager
    # before dispatch; it checks the declaration, not a destination the tool
    # takes from its input. A tool that opens no TCP connection on the agent's
    # side declares VERIFIED_NO_AGENT_SIDE_EGRESS; stdio MCP is one such case.
    network_egress: Optional[Union[Sequence[Tuple[str, int]], object]] = None
    # The isolation a dispatch of this tool runs under through an executor
    # that holds a security manager. None, the default, runs in-process
    # unless the tool is named under limits.compute.tools with some bound
    # configured. IsolationLevel.BOUNDED runs acall in a bounded child process
    # once compute bounds are configured (with none it runs in-process):
    # fairlib rebuilds the tool there from its class and
    # bounded_construction(), sends the validated input's wire form, validates
    # it again with validate_tool_input and returns the output_schema value;
    # the tool writes no sandbox code.
    # IsolationLevel.ISOLATED always runs in an isolated child, bounds or
    # none, never in-process. Where the manager's workspace reaches no level
    # the run needs, the tool is refused with SandboxUnavailableError when it
    # first becomes visible in a run. The manager's capability
    # bag travels to the child, where a manager built from it alone checks
    # the grants acall checks. At ISOLATED the child reaches the paths of
    # path_grants: with no bag the declaration alone, under a bag the
    # intersection of the declaration and the bag's path prefixes; a
    # MUTATING isolated tool that declares nothing writes every path the
    # bag grants, and with no bag reaches no path. The child holds no
    # egress allowlist, so a tool that reaches the network
    # cannot declare an isolation level. An instance may raise its class's
    # level, never lower it: the executor refuses an instance whose level
    # does not satisfy the class declaration. At ISOLATED fairlib rebuilds the
    # tool in the child from its own module, so that module imports only what
    # the backend grants the child to read; keep code the child never runs,
    # a check_conformance call among it, in another module.
    # What acall prints in a child, through print, sys.stdout or descriptor 1,
    # lands on the run's stderr, which no observation shows unless a bound
    # stops the run; return what the model should read in the output_schema
    # value.
    isolation: Optional[IsolationLevel] = None
    # Declare on the class the isolation the commands of this tool need when acall
    # stays in the agent's process and runs them through context.workspace.exec.
    # Registration refuses one an instance holds or a property computes, and a tool
    # that leaves None, the default, cannot call exec. A tool running a command at
    # IsolationLevel.ISOLATED declares each program it starts in executables and
    # every path it needs in path_grants, since it is granted nothing else, and
    # under a capability bag only what the bag also grants. Do not also declare
    # isolation: a tool declaring both can never run its commands. Under a
    # manager whose workspace does not reach this level, the tool is refused
    # with SandboxUnavailableError when it first becomes visible in a run.
    exec_isolation: Optional[IsolationLevel] = None
    # Declare True when acall reads this host's files itself, as it can then run
    # only on a workspace whose Isolation.fairlib_inside is True. A tool declaring
    # this, isolation or path_grants cannot run on any other.
    reads_host: bool = False
    # Declare on the class how far the text this tool's results put before the
    # model can be trusted. Declare Taint.CLEAN only when neither the
    # observation nor the failure text holds anything but the model's own text
    # and what the tool computed: no file, page, record or other party's text.
    # Anything a tool reads from outside keeps the default, Taint.UNTRUSTED.
    # Registration refuses a value other than a Taint, and one an instance
    # holds or a property computes, so every route a dispatch takes reads the
    # one declaration; a call that runs the tool carries it on its result.
    output_taint: Taint = Taint.UNTRUSTED
    output_media: frozenset[str] = frozenset()
    """The media types the blocks of this tool's results may have, such as image/png.

    Declare every media type output.media() can return, as a frozenset of
    non-empty str; the default, empty, declares none. The executor fails a
    call whose result holds a block of a type not declared here, and an agent
    refuses, before any model call, a tool that declares a type its model's
    input_media does not name.
    """

    executables: Tuple[str, ...] = ()
    """Host programs this tool's isolated child may execute beyond the interpreter.

    A tuple; each is a bare program name, never a path. Each name is a read and
    execute grant of that program's file, not a bound on what the child
    executes. The confinement is the boundary: a program the child runs, or
    writes and runs, is confined like the child. Honored at
    IsolationLevel.ISOLATED only, and resolved there only; a bounded dispatch
    has nothing to grant and ignores it. Each name must resolve, on the
    backend's host, to a regular executable file it may grant; one that does
    not refuses the run before it starts, naming the program. A script's first
    interpreter must be declared as well, so a script starting with
    #!/usr/bin/env X needs env and X declared; the check covers the first
    interpreter only. fairlib's own backend looks a bare name up on a fixed
    search path, never the agent's PATH; python3 and python start the running
    interpreter as it was started, from the interpreter's directory when its
    entry of the name is that interpreter, otherwise through a script in a
    directory the child's PATH holds first, before the directories the other
    declared names were found in. The default, empty, grants nothing beyond the
    interpreter. Inside the isolated child a tool may be unable to signal a
    program it starts, so subprocess.run with a timeout cannot end one below
    Landlock ABI 6; a declared program's time bound is the dispatch wall
    (limits.compute.tools.<name>.wall_seconds).
    """

    path_grants: Optional[PathGrants] = None
    """Declare every host path this tool's isolated run needs, read and write (PathGrants).

    Set a class attribute, or an instance attribute at construction: a rooted
    file tool declares its root, read for a read-only tool and write for a
    mutating one, and only a MUTATING tool declares a write path. It counts at
    IsolationLevel.ISOLATED only. With no capability bag a run reaches what you
    declare, and under a bag the intersection of that and the bag's path prefixes,
    never wider than either. Declare None or a PathGrants, and only paths that
    exist, pass no link, and are not ones an isolated run is never granted (the
    filesystem root, the interpreter, the fairlib package): anything else is
    refused before a run starts. The default, None, grants nothing.
    """

    def bounded_construction(self) -> Mapping[str, JsonValue]:
        """Return the keyword arguments that rebuild this tool in a bounded child.

        The child is a clean interpreter, so it constructs the tool's class
        again from plain JSON data; a tool whose constructor takes no
        arguments needs nothing here, which is the default. A tool with
        constructor parameters returns the values that reproduce this
        instance (a rooted file tool returns its root); a required
        parameter with no override is refused before any child starts.
        """
        return {}

    async def on_run_start(self, context: ToolRunContext) -> None:
        """Start the state this tool keeps per run; the default does nothing.

        Awaited once per tool instance per run id, when the instance first
        becomes visible under that id. A new executor or process, or an id an
        executor forgot after 1024 others, fires it again, so a tool that keeps
        runs apart keys its state by context.run_id. It is no dispatch: it runs
        in the parent, under no isolation, egress check or bound. A FairlibError
        propagates, any other failure is a ToolInvocationError naming the tool,
        and either fails the run, or the call whose dispatch started the tool.
        """
        return None

    async def run_state(self) -> JsonValue:
        """Return this tool's per-run state as JSON; the default returns None.

        It is awaited after each tool step a top-level run commits and when the
        run pauses, so what it returns is the state as of that step.
        """
        return None

    async def restore_run_state(self, state: JsonValue) -> None:
        """Take back a state this tool's run_state returned; the default ignores it.

        It is awaited when a run resumes, after a pause or a crash, with the
        latest state saved, once on_run_start has run for the run's id.
        """
        return None

    @abstractmethod
    async def acall(self, tool_input: Any, context: ToolCallContext) -> ToolOutput:
        """Run the tool's logic over a validated input model.

        Args:
            tool_input: An instance of this tool's input_schema, already
                validated by the executor. The base declares it as Any so a
                tool annotates its own schema, for example
                acall(self, tool_input: CalculatorInput, context: ToolCallContext),
                and type checkers accept that as the override.
            context: This call's own, which most tools never read. A tool that
                keeps state per run keys it on context.run_id, and reads
                context.call_id, fairlib's id for the call, always a str, to
                name this call. A tool that runs a
                program awaits context.workspace.exec, which reads what the
                tool declares and refuses, typed, where nothing can run, so
                the tool writes no check. Reach a workspace only through
                context.workspace, never through context.security or a
                backend of the tool's own: a run reached any other way is held
                to none of the tool's declarations and leaves no
                BoundedRunEvent, which the tool conformance suite fails. A
                tool that learns a host while running holds it to
                context.security.check_egress(host, port), and one that may
                run with no manager bound checks context.security for None.
                context.taint is how far the text the run's context holds can
                be trusted, for a tool to weigh before it acts on that text;
                a loop the tool runs reads no weaker a taint than it, whatever
                that loop passes, so the tool passes nothing on for it. A
                tool keeps none of it past the call. In a bounded child the
                two ids are the dispatch's and the workspace is one that
                always refuses.

        Returns:
            An instance of this tool's output_schema (or of a subclass of
            it). The executor renders it to the observation string and
            refuses any other result with ToolInvocationError.

        Raises:
            ToolInvocationError: when the tool cannot complete. Tools raise
                the typed error rather than returning a formatted error
                string, so the failure travels on the typed channel the agent
                loop reads.
            InputRequired: any tool in the parent may raise it to ask a
                person; the call pauses, and its re-call reads the answers in
                context.responses and the state in context.state. In a bounded
                child it is refused, and inside a delegation it is a failed call.
            CapabilityAttenuationError, ConfigurationError: a security
                refusal raised inside acall (a nested agent's, a refused
                read of the bound manager's bag through its check methods,
                a manager bound wider than the bag already bound) is let
                through unchanged; it ends the agent's run instead of
                reaching the model as an observation.

        The executor wraps untyped exceptions into ToolInvocationError on the
        agent path. Before dispatch it applies input validation, the
        capability bag's tool grant, the external-tool budget check, the
        security manager's input scan and the egress check of the declared
        network_egress targets, and it runs the tool bounded as its isolation
        declaration or its limits.compute.tools entry asks; a direct acall in
        a unit test passes a context it builds with public names, and sees raw
        exceptions and none of those checks.
        """
        ...


class ToolSource(ABC):
    """A collection of tools an adopter writes and passes to ToolRegistry.add_source.

    id names the source in refusals and is unique within a registry. MCP
    servers, tool search and per-step filtering are all sources. Names are
    unique within a source, and a tool listed for a step is the same object
    every time that step asks. A name another source or a registered tool
    holds is refused, typed, at the read that first shows it. A failure of a
    source raises a FairlibError, which propagates; any other exception is
    refused as a ConfigurationError naming the source. fairlib does the
    opening, reading and closing, so a source names no registry method.
    """

    id: str

    @abstractmethod
    async def tools(self, context: ToolSourceContext) -> Sequence[AbstractTool]:
        """Return the tools this source offers for context.step.

        The answer may differ between steps. It is read at the start of each
        run and before each step's planner call, and possibly more than once
        for one step, so it counts nothing per read. Each tool is held to what
        ToolRegistry.register_tool asks.
        """
        ...

    async def open(self, context: ToolSourceContext) -> None:
        """Take what the source holds for its runs, such as a connection; the default does nothing.

        Awaited before the source is first read for a run. It may be awaited
        once for several overlapping runs, with the context of any one of them,
        so it takes nothing per run, and it may be awaited again for a later
        run. An open that raises releases what it took, and no close follows.
        """
        return None

    async def close(self) -> None:
        """Release what open took; the default does nothing.

        Awaited after the last overlapping run ends, on every path, an error
        included. A failure here is logged and leaves the run's outcome as it
        is, so a source does not rely on one being seen.
        """
        return None
