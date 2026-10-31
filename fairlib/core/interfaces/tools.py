# <NOT_REVIEWED>
"""
Abstract base classes for Tools and Tool Registries.

A tool is the framework's effector: the unit that lets an agent act on the
world. The contract is typed end to end. A tool declares a Pydantic input
schema and output schema, the class of side effect it has, and the
capability it needs, and implements a single async call method that takes a
validated input model and returns a typed output. Tools never parse raw
strings themselves and never hand-format error strings.
"""

from abc import ABC, abstractmethod
from typing import (
    Any,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
    TypeVar,
    Union,
    cast,
)

from pydantic import BaseModel

from fairlib.core.errors import (
    AmbiguousToolError,
    ConfigurationError,
    ToolNotFoundError,
)
from fairlib.core.json_utils import MAX_QUOTED_KEY_CHARS
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exact_str,
    exception_text,
    type_name,
)
from fairlib.core.message import FINAL_ANSWER_TOOL
from fairlib.core.sandbox import IsolationLevel, JsonValue, PathGrants
from fairlib.core.tool_declarations import tool_name_refusal
from fairlib.core.tool_input_schema import input_json_schema
from fairlib.core.types import SideEffect, ToolOutput, ToolRunContext


class AbstractTool(ABC):
    """The abstract base class for all tools.

    A concrete tool declares the contract attributes below as class
    attributes (a tool whose schema is fixed) or sets them per instance (a
    tool built dynamically, such as one adapting an MCP server's schema),
    and implements acall. The executor is the only caller of acall in
    production; it passes a validated instance of input_schema and renders
    the returned output, so a tool never sees a raw string and never returns
    one. ToolRegistry refuses a tool that does not hold name, description,
    input_schema, output_schema and side_effect (validate_tool_declarations).

    name is the key the planner dispatches on and the text the model writes
    to call the tool, so every reply format must be able to write it: it is
    one line with no surrounding whitespace, holds no lone surrogate (UTF-8
    cannot encode one), and holds none of the key-value reply labels
    (KEY_VALUE_LABELS: Thought:, Action:, tool_name:, tool_input:) in any
    ASCII letter case (fold_label_case), also inside a word, as
    transaction:get holds action:. Inner spaces and a colon outside a label
    are legal. final_answer is reserved. register_tool refuses a name that
    breaks any of these rules with ConfigurationError.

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
    # takes from its input. Use VERIFIED_NO_AGENT_SIDE_EGRESS for stdio MCP.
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
    # none, and where no manager reaches that level the dispatch raises
    # SandboxUnavailableError, never in-process. The manager's capability
    # bag travels to the child, where a manager built from it alone checks
    # the grants acall checks. At ISOLATED the child reaches the paths of
    # path_grants: with no bag the declaration alone, under a bag the
    # intersection of the declaration and the bag's path prefixes; a
    # MUTATING isolated tool that declares nothing writes every path the
    # bag grants, and with no bag reaches no path. The child holds no
    # egress allowlist, so a tool that reaches the network
    # cannot declare an isolation level. An instance may raise its class's
    # level, never lower it: the executor refuses an instance whose level
    # does not satisfy the class declaration.
    isolation: Optional[IsolationLevel] = None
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
    """Host paths this tool's isolated child is granted, read and write (PathGrants).

    A class attribute, or an instance attribute set at construction: a
    rooted file tool declares its root, read for a read-only tool and write
    for a mutating one. Honored at IsolationLevel.ISOLATED only, where each path
    is a kernel rule; with no capability bag the declaration alone applies,
    and under a bag the child gets the intersection of the declaration and
    the bag's path prefixes, never wider than either. The dispatch reads it
    once, before any child starts, and refuses a value that is neither None
    nor a PathGrants, a path that does not exist, one that now passes a link, and
    one an isolated child is never granted (the filesystem root, the
    interpreter, the fairlib package). A write path belongs to a MUTATING
    tool. A manager that runs the request itself honors the declaration or
    refuses the run. The default, None, grants nothing.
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

    def on_run_start(self, context: ToolRunContext) -> None:
        """Reset the state this tool keeps per agent run; the default does nothing.

        A tool that numbers or gathers across its calls within one run (a
        grounding tool's [S1], [S2] markers) starts that state again here,
        and what the previous run left stays readable until then.
        SimpleAgent calls it on every registered tool once at the start of
        each run, resumed runs included, through
        AbstractToolExecutor.start_run and before the run's first model
        call; an agent loop of one's own calls start_run itself.

        It is not a dispatch: no isolation, egress check or compute bound
        applies, and the method of an ISOLATED tool runs in the parent on the
        parent's instance, so it does no I/O. It is synchronous and returns
        None. One instance registered with two agents that run at once
        shares its state between them; a tool that must keep runs apart keys
        that state by context.run_id. Numbering restarts per run, but a
        stateful agent's memory still holds what earlier runs wrote, labels
        included, so a check of one run's output reads that run's state, and
        an agent whose runs are unrelated is built stateless. A FairlibError
        raised here propagates; any other exception is wrapped as a
        ToolInvocationError naming the tool. Either fails the run before its
        first step.
        """
        return None

    @abstractmethod
    async def acall(self, tool_input: Any) -> ToolOutput:
        """Run the tool's logic over a validated input model.

        Args:
            tool_input: An instance of this tool's input_schema, already
                validated by the executor. The base declares it as Any so a
                tool annotates its own schema, for example
                acall(self, tool_input: CalculatorInput), and type checkers
                accept that as the override.

        Returns:
            An instance of this tool's output_schema (or of a subclass of
            it). The executor renders it to the observation string and
            refuses any other result with ToolInvocationError.

        Raises:
            ToolInvocationError: when the tool cannot complete. Tools raise
                the typed error rather than returning a formatted error
                string, so the failure travels on the typed channel the agent
                loop reads.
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
        a unit test sees raw exceptions and none of those checks.
        """
        ...


_T = TypeVar("_T", bound=AbstractTool)


class AbstractToolRegistry(ABC):
    """An interface for a class that manages a collection of tools.

    A concrete registry implements two methods: store a tool (_register_tool),
    and expose every registered tool as a name-to-tool mapping. Name is the
    key the planner dispatches on, so get_all_tools and get_by_name are the
    name-keyed surface. On top of that, this base provides type-safe lookup:
    get and try_get resolve a tool by its class and return a correctly-typed
    result, so a rename surfaces at the type checker rather than as a
    runtime miss.

    Tool names: a name is one line with no surrounding whitespace, no lone
    surrogate and no key-value reply label (KEY_VALUE_LABELS, in any ASCII
    letter case), so every reply format can write it, as AbstractTool
    states; final_answer (FINAL_ANSWER_TOOL) is the planner final-answer
    sentinel and must not be registered as a tool. register_tool is a
    template method that enforces both (_validate_tool_name), and the
    input_schema contract AbstractTool states (_validate_input_schema), on
    every concrete registry before calling _register_tool. A registry that
    adds tools another way (discovery) applies both checks to each tool it
    adds.
    """

    def _validate_tool_name(self, tool: AbstractTool) -> None:
        """Refuse a tool whose name is missing, empty, reserved, or not writable in every reply format.

        A name is one line with no surrounding whitespace, holds no lone
        surrogate, and holds none of KEY_VALUE_LABELS under fold_label_case,
        also inside a word, so a JSON reply and a key-value reply can both
        write it and read it back whole.

        Raises:
            ConfigurationError: Naming the name, quoted and bounded, and the
                reason.
        """
        name = getattr(tool, "name", None)
        if not isinstance(name, str) or not name.strip():
            raise ConfigurationError("Tool must have a non-empty str name.")
        if name.strip().lower() == FINAL_ANSWER_TOOL:
            raise ConfigurationError(
                f"Tool name {name!r} is reserved; it shadows the planner "
                f"final-answer sentinel {FINAL_ANSWER_TOOL!r}."
            )
        reason = tool_name_refusal(name)
        if reason is not None:
            raise ConfigurationError(
                f"Tool name {repr(bounded(name, MAX_QUOTED_KEY_CHARS))} is "
                f"refused: {reason}. A tool name is one line with no "
                "surrounding whitespace, no lone surrogate and no key-value "
                "reply label, so every reply format can write it."
            )

    def _validate_input_schema(self, tool: AbstractTool) -> None:
        """Refuse a tool whose input_schema has no input JSON Schema (input_json_schema).

        Raises:
            ConfigurationError: naming the tool and the reason: the schema is
                not a BaseModel with named fields (a RootModel is not), it
                uses a shape outside the tool input grammar (naming the
                class, the field and the construct), or pydantic cannot
                generate its JSON Schema.
        """
        name = getattr(tool, "name", None)
        label = exact_str(name) if exact_isinstance(name, str) else type_name(tool)
        try:
            input_json_schema(getattr(tool, "input_schema", None))
        except ConfigurationError as exc:
            raise ConfigurationError(
                f"Tool '{label}' input_schema is refused: {exception_text(exc)}"
            ) from exc

    def register_tool(self, tool: AbstractTool) -> None:
        """Add a tool to the registry, keyed by its name."""
        self._validate_tool_name(tool)
        self._validate_input_schema(tool)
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

        Shared resolver for get and try_get: it raises on ambiguity so both
        getters reject a non-unique type identically, and they differ only in
        how they treat zero matches. Tool names may be empty on a registry
        that does not enforce them, so the ambiguity message sorts on a
        non-None key.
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
        """Return the single registered tool that is an instance of tool_type,
        typed as tool_type.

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
        """Return the registered tool with this name, the lookup the planner
        dispatches on. Raises rather than returning None so a missing tool is
        a typed failure on the same channel as the type-safe getters.

        Raises:
            ToolNotFoundError: no tool is registered under name.
        """
        tool = self.get_all_tools().get(name)
        if tool is None:
            raise ToolNotFoundError(f"No tool is registered under the name '{name}'.")
        return tool
