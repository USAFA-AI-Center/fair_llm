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
from dataclasses import dataclass
from enum import Enum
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
    FairlibError,
    ToolInputValidationError,
    ToolInvocationError,
    ToolNotFoundError,
)
from fairlib.core.interfaces.planner import KEY_VALUE_LABELS, fold_label_case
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
from fairlib.core.text_hygiene import LONE_SURROGATE
from fairlib.core.tool_input_schema import input_json_schema


class SideEffect(Enum):
    """The class of side effect a tool has, used to decide how to dispatch it.

    A tool declares exactly one value, the most restrictive that applies. The
    value is the dispatch-safety summary, not an enumeration of everything
    the tool touches (that is the domain of required_capability). READ_ONLY
    and EXTERNAL_READ are safe to run in parallel (parallel_safe is the one
    predicate that says so); only READ_ONLY may be cached. MUTATING and
    EXTERNAL both run sequentially and are never cached; they differ only in
    whether the effect lands on local state or on a remote service, which
    informs capability and security reasoning rather than dispatch.
    EXTERNAL_READ reaches the network like EXTERNAL but is idempotent.
    Session-stateful device tools (a PLC connection that mutates remote
    state across calls) use EXTERNAL, not EXTERNAL_READ, even when
    individual calls look like reads.

    The rule for picking a value: if the tool mutates local state at all it
    is MUTATING; otherwise if it reaches outward and is idempotent read-only
    it is EXTERNAL_READ; otherwise if it only reaches outward (network, an
    LLM, an external service) it is EXTERNAL; otherwise it is READ_ONLY.

    Parallel dispatch is cooperative: the executor gathers a READ_ONLY or
    EXTERNAL_READ group on one event loop, so an acall that blocks
    (time.sleep, subprocess calls, synchronous HTTP or file I/O) holds the
    loop and the group degrades to sequential cost with no error and no
    event to say so. A tool whose body blocks must hand the blocking work to
    a thread (asyncio.to_thread) to run in parallel with its siblings, and a
    body handed to a thread owns every piece of state it touches: state a
    library keeps for the whole process (a global figure stack, a shared
    HTTP session) gets one serialization point in the tool.
    """

    READ_ONLY = "read_only"
    MUTATING = "mutating"
    EXTERNAL = "external"
    EXTERNAL_READ = "external_read"

    @property
    def parallel_safe(self) -> bool:
        """Whether calls with this side effect may run at the same time.

        True for READ_ONLY and EXTERNAL_READ, False for MUTATING and EXTERNAL.
        This is the one predicate an executor schedules by and a prompt
        catalog renders from; read a tool's member through
        scheduling_side_effect.
        """
        return self in (SideEffect.READ_ONLY, SideEffect.EXTERNAL_READ)


class ToolOutput(BaseModel):
    """Base class for every tool's typed output.

    A tool returns an instance of its declared output_schema, which is a
    subclass of this; an instance of a subclass of output_schema is one too.
    The executor and AbstractTool.invoke refuse any other result with
    ToolInvocationError, as the bounded child path does. The executor turns
    that instance into the observation string by calling render(). The
    default rendering is the JSON form of the model, which is readable by
    the planner and round-trips for any consumer that wants the structured
    value back.
    """

    def render(self) -> str:
        """Return the observation string the planner sees for this output."""
        return self.model_dump_json()


class TextResult(ToolOutput):
    """The shared output schema for a tool whose result is plain text. Its
    rendering is the text verbatim."""

    result: str

    def render(self) -> str:
        return self.result


class WorkerSummaryResult(ToolOutput):
    """Provenance-tagged final answer from a worker delegation.

    The manager observes only the summary field via render(); provenance
    fields travel on the typed object (and optionally via the communicator).
    The worker's internal transcript is cleared and never enters the parent's
    context; summary is the worker's final answer string (not a transcript).
    """

    summary: str
    worker_name: str
    ok: bool = True
    parent_agent_id: str = ""
    worker_agent_id: str = ""
    delegation_id: str = ""

    def render(self) -> str:
        return self.summary


class StringInput(BaseModel):
    """The shared input schema for a tool that takes a single string.

    Declare StringInput for a tool that parses its own payload: a JSON object
    sent to it arrives in input as text.
    """

    input: str


def is_payload_schema(schema: object) -> bool:
    """Whether schema is StringInput or a subclass: a tool that parses its own payload."""
    return isinstance(schema, type) and issubclass(schema, StringInput)


# Sentinel for a tool verified to make no agent-side TCP connections (stdio MCP).
VERIFIED_NO_AGENT_SIDE_EGRESS = object()


def is_verified_no_agent_side_egress(egress: object) -> bool:
    """True when egress is the verified-no-TCP sentinel (not an empty sequence)."""
    return egress is VERIFIED_NO_AGENT_SIDE_EGRESS


def declares_network_reach(tool: object) -> bool:
    """Whether a tool says it may open connections while it runs.

    True when the tool declares reaches_network, declares outbound targets
    (the verified-no-egress sentinel is the one declaration that says the
    opposite), or has an EXTERNAL or EXTERNAL_READ side effect. The bounded
    child holds no egress allowlist to validate a connection against, so
    this is the predicate that keeps such a tool out of it, asked the same
    way by the dispatch policy and by the tool conformance suite.
    """
    if getattr(tool, "reaches_network", False) is True:
        return True
    egress = getattr(tool, "network_egress", None)
    if egress is not None and not is_verified_no_agent_side_egress(egress):
        return True
    side_effect = getattr(tool, "side_effect", None)
    return exact_isinstance(side_effect, SideEffect) and side_effect in (
        SideEffect.EXTERNAL,
        SideEffect.EXTERNAL_READ,
    )


def scheduling_side_effect(tool: object) -> SideEffect:
    """The side-effect member a tool is scheduled by.

    The declared member, else MUTATING (missing, None, or any other value),
    the most conservative class, so a tool that declares no member never
    runs at the same time as another call. This is the one read an executor
    and a prompt catalog make of a tool's side_effect.
    """
    value = getattr(tool, "side_effect", None)
    if exact_isinstance(value, SideEffect):
        return value
    return SideEffect.MUTATING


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


@dataclass(frozen=True)
class ToolRunContext:
    """What a tool is told when an agent run starts; the argument of AbstractTool.on_run_start.

    Attributes:
        run_id: An id unique to the run (a uuid4 hex string in SimpleAgent),
            the same for every tool of that run, for a tool that keys its
            run-scoped state per run.
    """

    run_id: str


class AbstractTool(ABC):
    """The abstract base class for all tools.

    A concrete tool declares the contract attributes below as class
    attributes (a tool whose schema is fixed) or sets them per instance (a
    tool built dynamically, such as one adapting an MCP server's schema),
    and implements acall. The executor is the only caller of acall in
    production; it passes a validated instance of input_schema and renders
    the returned output, so a tool never sees a raw string and never returns
    one.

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

    path_grants: PathGrants = PathGrants()
    """Host paths this tool's isolated child is granted, read and write (PathGrants).

    A class attribute, or an instance attribute set at construction: a
    rooted file tool declares its root, read for a read-only tool and write
    for a mutating one. Honored at IsolationLevel.ISOLATED only, where each path
    is a kernel rule; with no capability bag the declaration alone applies,
    and under a bag the child gets the intersection of the declaration and
    the bag's path prefixes, never wider than either. The dispatch reads it
    once, before any child starts, and refuses a value that is not a
    PathGrants, a path that does not exist, one that now passes a link, and
    one an isolated child is never granted (the filesystem root, the
    interpreter, the fairlib package). A write path belongs to a MUTATING
    tool. A manager that runs the request itself honors the declaration or
    refuses the run. The default, empty, grants nothing.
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

    async def invoke(self, tool_input: BaseModel) -> ToolOutput:
        """Run acall with typed ToolInvocationError wrapping and the
        output_schema guard, after checking the input's type.

        This is a test and authoring convenience, not the production dispatch
        path. Compared to ToolExecutor.aexecute it skips input normalization,
        security-manager input scans, network egress enforcement, and event
        emission. Use ToolExecutor or the agent loop for real tool calls.

        The one check it makes first: input_schema must be a BaseModel
        subclass and tool_input an instance of it, or ToolInputValidationError
        is raised before acall runs. Unlike the executor, invoke does not
        re-validate a different model into the schema. The result is checked
        as the executor checks it: anything but an instance of output_schema
        raises ToolInvocationError.
        """
        try:
            name = getattr(self, "name", None)
        except Exception:  # a name that cannot be read labels by the tool's type
            name = None
        tool_name = name if type(name) is str else type_name(self, "tool")
        try:
            schema = getattr(self, "input_schema", None)
            # The builtin isinstance on the input is the executor's own test.
            accepted = (
                exact_isinstance(schema, type)
                and issubclass(schema, BaseModel)
                and isinstance(tool_input, schema)
            )
        except FairlibError:
            raise
        except Exception as exc:
            raise ToolInputValidationError(
                f"Tool '{tool_name}' could not check tool_input against its "
                f"input_schema: {exception_text(exc)}",
                tool_name=tool_name,
            ) from exc
        if not accepted:
            raise ToolInputValidationError(
                f"Tool '{tool_name}' takes an instance of its BaseModel "
                f"input_schema, got {type_name(tool_input)}",
                tool_name=tool_name,
            )
        try:
            result = await self.acall(tool_input)
        except ToolInvocationError:
            raise
        except Exception as exc:
            raise ToolInvocationError.wrap(tool_name, exc) from exc
        return _declared_output(self, tool_name, result)


def _declared_output(tool: object, tool_name: str, result: object) -> ToolOutput:
    """Return result when it is an instance of the tool's declared output_schema.

    The one check of an in-process result, made by AbstractTool.invoke and
    by the executor. The result and the schema are the tool's objects: the
    result is classified by its real type and named by that type, never
    rendered through its own methods, and an instance of a subclass of the
    schema passes. A result that is not a ToolOutput, a tool that declares
    no ToolOutput subclass as its output_schema, and a ToolOutput of another
    type each raise ToolInvocationError naming the tool and the returned
    type, the last also the declared type.
    """
    returned = type_name(result)
    if not exact_isinstance(result, ToolOutput):
        raise ToolInvocationError(
            f"Tool '{tool_name}' returned {returned}, which is not a ToolOutput.",
            tool_name=tool_name,
        )
    try:
        schema = getattr(tool, "output_schema", None)
        if exact_isinstance(schema, type) and issubclass(schema, ToolOutput):
            declared: Optional[Type[ToolOutput]] = schema
            declared_name = exact_str(schema.__name__)
        else:
            declared, declared_name = None, ""
    except FairlibError:
        raise
    except Exception:  # a schema that cannot be read is no declaration
        declared, declared_name = None, ""
    if declared is None:
        raise ToolInvocationError(
            f"Tool '{tool_name}' returned {returned} and declares no ToolOutput "
            "output_schema.",
            tool_name=tool_name,
        )
    if not exact_isinstance(result, declared):
        raise ToolInvocationError(
            f"Tool '{tool_name}' returned {returned}, which is not an instance of "
            f"its declared output_schema {declared_name}.",
            tool_name=tool_name,
        )
    return result


_T = TypeVar("_T", bound=AbstractTool)


def tool_name_refusal(name: str) -> Optional[str]:
    """Why no reply format can write name as a tool name, or None when every one can.

    The registry's name rule, the tool conformance suite's name check and
    ReActPlanner's stored turn read it, so the suite and the registry
    refuse the same names. The label test folds ASCII case only
    (fold_label_case), as the key-value reader matches its labels.
    """
    text = exact_str(name)
    if text.splitlines() != [text]:
        return "it holds a line break"
    if text != text.strip():
        return "it starts or ends with whitespace"
    if LONE_SURROGATE.search(text):
        return "it holds a lone surrogate, which UTF-8 cannot encode"
    folded = fold_label_case(text)
    for label in KEY_VALUE_LABELS:
        if fold_label_case(label) in folded:
            return f"it holds the key-value reply label {label!r} in some letter case"
    return None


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
