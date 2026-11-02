# <NOT_REVIEWED>
"""
Abstract interface for a Security Manager: the contract for components that
sandbox code execution and validate potentially malicious input on behalf of
an agent.
"""

import abc
from typing import TYPE_CHECKING, Any, Literal, Mapping, Optional

from pydantic import BaseModel

from fairlib.core.bounded_dispatch import (
    bounded_tool_output,
    dispatch_bounds,
    require_reached_level,
    tool_name_of,
)
from fairlib.core.bounded_request import bounded_tool_request, code_run_arguments
from fairlib.core.errors import (
    CapabilityDeniedError,
    ConfigurationError,
    GrantKind,
    SandboxUnavailableError,
)
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.limits import type_name
from fairlib.core.sandbox import (
    BOUNDED_TOOL_ENTRY_POINT,
    CODE_RUN_ENTRY_POINT,
    BoundedDispatch,
    BoundedResult,
    ComputeBounds,
    IsolationLevel,
    JsonValue,
    code_run_result,
)
from fairlib.core.security_context import _bag_of
from fairlib.core.types import ToolCallContext, ToolOutput

if TYPE_CHECKING:
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.event_bus import AgentEventBus


class AbstractSecurityManager(abc.ABC):
    """
    An abstract interface for a class that handles security-sensitive operations.

    A manager gives two guarantees. The first is bounded compute for fairlib's
    own code: run_bounded and arun_bounded run a registered entry point in a
    child process under a ComputeBounds. That is a resource bound, not
    isolation. A BOUNDED child runs as the same user with no isolation; it can
    read the user's files, SSH keys and .env; read the parent's environment
    through /proc/<ppid>/environ; open any socket, including a reachable
    docker.sock; signal or kill the agent; and escape the group kill by leaving
    the process group, with setpgid() or setsid(). RLIMIT_CPU is per process,
    not per tree; the number of processes and threads the child's tree holds is
    bounded only by the max_tasks bound, where a user systemd session can hold
    it; disk is bounded only per file, by the file_bytes bound when it is set,
    never as a total, and the removal of the child's work directory after the
    kill is not time-bounded either. BOUNDED is for fairlib's own compute,
    never for model-written code. The second is execution of model-written code
    only in a child at IsolationLevel.ISOLATED, never in this process, through
    sandbox_code_execution or a code tool's driver: the child reads only the
    interpreter, its libraries and the code it runs, writes only its own working
    directory, opens no network or listening socket (only a connected Unix
    stream pair) and signals nothing outside its own process group. A host or a
    manager that cannot give that level refuses the run. The concrete
    sandbox_code_execution runs fairlib's code-run entry point, which verifies
    Landlock and seccomp confinement in its own process, so a manager that
    reaches the isolated level by another mechanism, such as a container or a
    microVM, overrides sandbox_code_execution and asandbox_code_execution.
    That override serves the callers of those two methods. CodeExecutionTool
    and RunPythonTool each run their own driver through arun_bounded at the
    isolated level, and the driver checks the same confinement in its own
    process, so the tools need fairlib's isolated worker, as ShellTool does.
    Alongside both, input
    validation inspects data from external sources (users, tools) so it is
    safe and conforms to the expected format.

    Capability enforcement is opt-in by design for 1.0: a manager with no
    capability bag enforces no grants. The inherited check_tool_capability,
    check_path_capability, check_host_capability and check_model_capability
    enforce whatever get_capability_bag returns: None permits, and any bag
    is default-deny, so an empty bag denies every tool, path, host, and
    model. The base class stores no bag: its set_capability_bag refuses one,
    so a manager that holds bags implements get_capability_bag,
    set_capability_bag and with_capability_bag, and inherits the checks.
    The default validate_network_egress asks check_host_capability, so a bag
    governs declared egress too. Changing the enforcement default requires a
    major-version release.
    """

    def check_external_tool_budget(self, *, tool_name: str = "") -> None:
        """Refuse when a per-run EXTERNAL tool-call ceiling is exhausted.

        Default no-op so duck-typed and legacy managers stay valid. Concrete
        managers that meter EXTERNAL calls override this.
        """
        return

    def record_external_tool_call(self) -> None:
        """Record one authorized EXTERNAL / EXTERNAL_READ dispatch.

        Default no-op. Concrete managers that meter EXTERNAL calls override this.
        """
        return

    def bind_event_bus(self, events: Optional["AgentEventBus"]) -> None:
        """Attach the bus this manager publishes its events on; None detaches it.

        A manager publishes on the one bus bound last: a later bind
        replaces the earlier one, and with_capability_bag hands the derived
        manager the bus this manager holds at that moment. SimpleAgent binds
        its own bus on the manager its executor holds when the agent is
        built, and build_worker_manager binds the team's bus before it
        derives the workers' managers, so every derived manager publishes
        where the team's subscribers listen. The default publishes nothing
        and keeps nothing; a manager that emits events (BudgetExceededEvent,
        BoundedRunEvent) overrides it.
        """
        return

    def sandbox_code_execution(
        self,
        code: str,
        *,
        language: Literal["python"] = "python",
        bindings: Optional[Mapping[str, JsonValue]] = None,
        bounds: Optional[ComputeBounds] = None,
    ) -> BoundedResult:
        """Run model-written code in an isolated child and return what it produced.

        Implemented here over run_bounded: the code runs through fairlib's
        code-run entry point at IsolationLevel.ISOLATED, a level no caller
        can lower, and a manager that runs nothing bounded refuses it.
        Before the code runs, that entry point verifies from the kernel that
        its own process is under Landlock and seccomp confinement, and
        refuses otherwise. A manager that reaches the isolated level by
        another mechanism, such as a container or a microVM, overrides this
        method and asandbox_code_execution, and keeps the nested-run rule
        run_bounded states. That override serves the callers of these two
        methods. CodeExecutionTool and RunPythonTool each run their own
        driver through arun_bounded at the isolated level, and the driver
        checks its own confinement as the code-run entry point does, so the
        tools need fairlib's isolated worker, as ShellTool does.

        The code runs as a module body whose globals are the bindings. The
        result's value is the JSON value the code leaves in a global named
        result (None when it sets none); raised carries the exception the
        code raised, stdout and stderr its output, and artifacts the files
        it wrote at the top level of its working directory, by name.

        Args:
            code: The source text to run.
            language: The language of code; python is the only one.
            bindings: Plain JSON values the code reads as globals, by name.
                Data reaches the code this way, never by formatting it into
                the source.
            bounds: A per-call opinion on the bounds, clamped to
                limits.compute as run_bounded says.

        Raises:
            ConfigurationError: A language other than python, code that is
                not a str, or bindings that are not identifiers mapped to
                plain JSON values; refused before any child starts.
            SandboxUnavailableError: This host or this manager cannot run
                a child at the isolated level, or the run's result reports
                a level that does not satisfy it.
            ResourceBoundExceededError: A bound stopped the run.
            SandboxWorkerError: The child failed outside the code.

        A result global that is not plain JSON data is the code's own
        failure: it comes back in raised, as a ConfigurationError.
        """
        arguments = code_run_arguments(code, language=language, bindings=bindings)
        result = self.run_bounded(
            CODE_RUN_ENTRY_POINT,
            arguments,
            bounds=bounds,
            required=IsolationLevel.ISOLATED,
        )
        return code_run_result(
            require_reached_level(self, result, IsolationLevel.ISOLATED)
        )

    async def asandbox_code_execution(
        self,
        code: str,
        *,
        language: Literal["python"] = "python",
        bindings: Optional[Mapping[str, JsonValue]] = None,
        bounds: Optional[ComputeBounds] = None,
    ) -> BoundedResult:
        """Run model-written code in an isolated child without blocking the loop.

        The asynchronous form of sandbox_code_execution, built on
        arun_bounded, with the same parameters, return value and errors,
        the nested-run rule run_bounded states included.
        """
        arguments = code_run_arguments(code, language=language, bindings=bindings)
        result = await self.arun_bounded(
            CODE_RUN_ENTRY_POINT,
            arguments,
            bounds=bounds,
            required=IsolationLevel.ISOLATED,
        )
        return code_run_result(
            require_reached_level(self, result, IsolationLevel.ISOLATED)
        )

    @abc.abstractmethod
    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        """
        Validates input data against a set of rules or a schema, such as a
        prompt-injection check, a type check, or a structural check.

        The ToolExecutor passes a tool input as its JSON text, the
        validated input model serialized with every field, so a pattern
        anchored to the start of a field, or one spanning a newline, tab,
        quote or backslash, meets that field's JSON form, not its raw text;
        a policy that inspects one field parses the JSON and reads it.

        Args:
            input_data: The data to validate (a user prompt, or a tool
                    input's JSON text from the executor).
            schema: An optional validation schema (a JSON Schema or Pydantic
                    model definition) the input must satisfy.

        Returns:
            True if the input is valid and safe, False otherwise.
        """
        ...

    def validate_network_egress(self, host: str, port: int) -> None:
        """Validate that outbound access to host:port is permitted.

        This is not a network sandbox: it validates declared (host, port)
        tuples only. The executor calls it for each entry in a tool's static
        network_egress declaration before dispatch; a destination a tool takes
        from its input is not checked. Enforcement is opt-in by design. A
        manager with neither a bag nor an allowlist permits all targets.

        Returns None when the egress is allowed. Denial is signaled by raising
        EgressPolicyDeniedError for an allowlist denial or CapabilityDeniedError
        for a bag denial, not by a return value. The executor wraps denials
        with the dispatching tool's name and preserves the cause. The default
        asks check_host_capability, so a manager's bag governs egress; an
        override that adds an allowlist keeps that call. A refused read of
        the bag raises its ConfigurationError, a security refusal the
        executor passes on unchanged, so the agent run ends with it.
        """
        self.check_host_capability(host, port)

    def requires_declared_egress(self) -> bool:
        """True when EXTERNAL tools must declare network_egress before dispatch."""
        return False

    def compute_bounds_for(
        self, tool: "AbstractTool", *, tool_name: Optional[str] = None
    ) -> Optional[BoundedDispatch]:
        """Return how a dispatch of tool runs, or None for in-process.

        Asked before every dispatch. The answer is the bounds and the level the
        run requires. It must not answer a tool's isolation declaration away: None
        for IsolationLevel.ISOLATED, or a level short of the declaration, ends in
        SandboxUnavailableError. A tool that reaches the network is refused with
        ConfigurationError, since a child holds no egress allowlist. tool_name is
        the name the registry dispatches under, the key of any policy; None reads
        the tool's own name.
        """
        return dispatch_bounds(tool, tool_name=tool_name)

    def available_levels(self) -> frozenset[IsolationLevel]:
        """Return the isolation levels a run of this manager reaches on this host.

        An application asks this before it offers a feature that needs a
        level (running model-written code needs IsolationLevel.ISOLATED)
        instead of learning it from a refusal. It is the host's standing
        answer; the available set a SandboxUnavailableError carries is what
        that one refusal found, and can be narrower: an isolated child that
        could not confine itself leaves out ISOLATED, a child that could not
        mark its inherited descriptors close-on-exec reaches no level, a run
        with a task bound and no user systemd session to hold it reaches no
        level, and a tool with no manager to run it reaches none. Levels are unordered,
        so the answer is a set and not a single highest level. A manager
        that runs children overrides this together with run_bounded and
        arun_bounded. The default is the empty set, the answer of a manager
        that runs nothing bounded: an unknown manager reaches nothing rather
        than claim a guarantee it cannot give.
        """
        return frozenset()

    def run_bounded(
        self,
        entry_point: str,
        arguments: Mapping[str, JsonValue],
        *,
        bounds: Optional[ComputeBounds] = None,
        required: IsolationLevel = IsolationLevel.BOUNDED,
        tool_name: Optional[str] = None,
    ) -> BoundedResult:
        """Run a registered entry point in a child process under resource bounds.

        The direct path for compute that is not a tool, and the primitive
        arun_tool_bounded is built on. A tool is run bounded by the executor,
        from its isolation declaration or its limits.compute.tools entry;
        fairlib's own code-running tools run the code they are given through
        the manager the executor binds. The call blocks until the child has
        ended and returns what its entry point produced: a BoundedResult
        carrying the returned JSON value, or the exception the entry point
        raised inside the child. A refusal and a tripped bound raise instead
        of returning.

        A bounded child does not start another: a run requested where
        current_isolation() is not None (inside a bounded child) is refused
        with SandboxUnavailableError. The inherited implementations of this
        method, arun_bounded and the two sandbox_code_execution methods
        refuse it through fairlib's runner; a manager that overrides any of
        them keeps that rule itself (security-manager conformance check
        nested_bounded_run_refused). The level is a context variable: the
        entry point's own thread and the asyncio.to_thread and
        copy_context().run calls fairlib makes carry it, but a plain thread,
        a ThreadPoolExecutor.submit or a loop.run_in_executor that the entry
        point's own code starts does not, so a run requested from one of
        those is not refused.

        Args:
            entry_point: A caller constant of the form package.module:function
                naming a function registered with bounded_entry_point in an
                installed package. It is never derived from model or tool
                input.
            arguments: The keyword arguments the entry point receives, as
                plain JSON data.
            bounds: A per-call opinion on the bounds, which the manager
                clamps to limits.compute; a per-call value tightens and never
                widens, the all-zero value included. None means the settings
                apply as they stand.
            required: The isolation level the run must reach; the manager
                refuses rather than run at a weaker one.
            tool_name: The name of the tool this run is a dispatch of, set
                by arun_tool_bounded; it names the run on its BoundedRunEvent
                and in the run's texts, so a consumer can attribute the run
                without inferring it from event order. None for compute
                that is not a tool: the run is then named by its entry point.

        The dispatch boundary still wraps an error with the dispatching
        tool's name and preserves the cause, as validate_network_egress
        says; tool_name does not change which error is raised.

        Raises:
            SandboxUnavailableError: This manager does not implement bounded
                runs, this platform cannot enforce them, or required is a
                level the manager does not reach. The default implementation
                always raises it; it never degrades to an in-process call.
            ResourceBoundExceededError: A bound stopped the run.
            SandboxWorkerError: The child could not be spawned, died, or
                replied with something missing, malformed or over its cap.
            ConfigurationError: The bounds cannot be enforced as written.
        """
        raise SandboxUnavailableError(
            f"{type(self).__name__} does not implement run_bounded; use a "
            "security manager that implements bounded runs, such as "
            "BasicSecurityManager.",
            required=required,
            available=(),
        )

    async def arun_bounded(
        self,
        entry_point: str,
        arguments: Mapping[str, JsonValue],
        *,
        bounds: Optional[ComputeBounds] = None,
        required: IsolationLevel = IsolationLevel.BOUNDED,
        tool_name: Optional[str] = None,
    ) -> BoundedResult:
        """Run a registered entry point in a child process without blocking the loop.

        The asynchronous form of run_bounded, with the same parameters,
        return value and errors. The synchronous core runs on a worker
        thread, and a cancelled await stops the child. The default
        implementation always raises SandboxUnavailableError; it never
        degrades to an in-process call. The nested-run rule run_bounded
        states applies here too.

        Two things a tool run in the child reads come from fairlib's own
        bounded worker, not from this method's contract. The level
        current_isolation() reads in the child is bound only by that
        worker, once the child's confinement at that level took, so a
        manager whose arun_bounded runs its own child without it leaves the
        level None there, and a tool that requires a level (ShellTool
        requires IsolationLevel.ISOLATED) refuses. So does a code tool's
        driver (CodeExecutionTool and RunPythonTool each run one at
        IsolationLevel.ISOLATED), which checks the Landlock and seccomp
        confinement of its own process and refuses in a child that has
        none. A tool request's arguments hold executables and path_grants
        fields when the tool declares them. For an isolated run this method
        grants those programs and paths, under the intersection with its
        capability bag, and removes both fields before the entry point runs,
        or refuses the run with ConfigurationError before any child starts.
        """
        raise SandboxUnavailableError(
            f"{type(self).__name__} does not implement arun_bounded; use a "
            "security manager that implements bounded runs, such as "
            "BasicSecurityManager.",
            required=required,
            available=(),
        )

    async def arun_tool_bounded(
        self,
        tool: "AbstractTool",
        tool_input: BaseModel,
        dispatch: BoundedDispatch,
        context: ToolCallContext,
        *,
        tool_name: Optional[str] = None,
    ) -> "ToolOutput":
        """Run one dispatch of tool in a child at the dispatch's level and return its output.

        Rebuild tool in the child from its class and bounded_construction(), with the
        validated input, context's ids and this manager's capability bag. Return the
        tool's output_schema ToolOutput. A result short of the required level is
        SandboxUnavailableError. What the tool raised, or an output the schema refuses,
        is ToolInvocationError; a reported denial is CapabilityDeniedError only if this
        bag denies it too. A dispatch that is not what compute_bounds_for answered, or
        what cannot cross to a child, is ConfigurationError before any child starts.
        """
        if type(dispatch) is not BoundedDispatch:
            raise ConfigurationError(
                "arun_tool_bounded takes the BoundedDispatch compute_bounds_for "
                f"answered, not a {type_name(dispatch)}."
            )
        name = tool_name_of(tool, tool_name)
        bag = _bag_of(self)
        request = bounded_tool_request(
            tool, tool_input, context, tool_name=name, capability_bag=bag
        )
        result = await self.arun_bounded(
            BOUNDED_TOOL_ENTRY_POINT,
            request,
            bounds=dispatch.bounds,
            required=dispatch.required,
            tool_name=name,
        )
        result = require_reached_level(self, result, dispatch.required)
        return bounded_tool_output(tool, result, tool_name=name, capability_bag=bag)

    def get_capability_bag(self) -> Optional["CapabilityBag"]:
        """Return the attached capability bag, or None when grants are not enforced.

        The default holds no bag. A manager that stores one returns it here,
        and the inherited check_* methods enforce it.
        """
        return None

    def set_capability_bag(self, bag: Optional["CapabilityBag"]) -> None:
        """Attach or clear the capability bag.

        The default stores nothing: clearing (None) is accepted, and a bag is
        refused with ConfigurationError rather than silently ignored, so a
        manager that is handed a bag implements get_capability_bag,
        set_capability_bag and with_capability_bag.
        """
        if bag is None:
            return
        raise ConfigurationError(
            f"{type_name(self)} stores no capability bag; a manager that holds "
            "one implements get_capability_bag, set_capability_bag and "
            "with_capability_bag."
        )

    def check_tool_capability(
        self, tool_name: str, required_capability: Optional[str] = None
    ) -> None:
        """Raise CapabilityDeniedError when the bag grants neither the tool's name nor its tag.

        With no bag (get_capability_bag returns None) every tool is permitted.

        Raises:
            CapabilityDeniedError: When the bag does not grant the tool.
            ConfigurationError: When this manager's bag answer is refused:
                its get_capability_bag raises, or answers something other
                than a CapabilityBag or None.
        """
        bag = _bag_of(self)
        if bag is None or bag.allows_tool(tool_name, required_capability):
            return
        raise CapabilityDeniedError(
            f"Tool '{tool_name}' is not granted by the capability bag.",
            grant_kind=GrantKind.TOOL,
            resource=tool_name,
        )

    def check_path_capability(self, path: str) -> None:
        """Raise CapabilityDeniedError when the path is not under a granted, normalized prefix.

        With no bag every path is permitted.

        Raises:
            CapabilityDeniedError: When the bag does not grant the path.
            ConfigurationError: When this manager's bag answer is refused:
                its get_capability_bag raises, or answers something other
                than a CapabilityBag or None.
        """
        bag = _bag_of(self)
        if bag is None or bag.allows_path(path):
            return
        raise CapabilityDeniedError(
            f"Path '{path}' is not granted by the capability bag.",
            grant_kind=GrantKind.PATH,
            resource=path,
        )

    def check_host_capability(self, host: str, port: int) -> None:
        """Raise CapabilityDeniedError when neither host nor host:port is granted.

        With no bag every host is permitted.

        Raises:
            CapabilityDeniedError: When the bag does not grant the host.
            ConfigurationError: When this manager's bag answer is refused:
                its get_capability_bag raises, or answers something other
                than a CapabilityBag or None.
        """
        bag = _bag_of(self)
        if bag is None or bag.allows_host(host, port):
            return
        raise CapabilityDeniedError(
            f"Host '{host}:{port}' is not granted by the capability bag.",
            grant_kind=GrantKind.HOST,
            resource=f"{host}:{port}",
        )

    def check_model_capability(self, model: str) -> None:
        """Raise CapabilityDeniedError when the model identifier is not granted.

        With no bag every model is permitted.

        Raises:
            CapabilityDeniedError: When the bag does not grant the model.
            ConfigurationError: When this manager's bag answer is refused:
                its get_capability_bag raises, or answers something other
                than a CapabilityBag or None.
        """
        bag = _bag_of(self)
        if bag is None or bag.allows_model(model):
            return
        raise CapabilityDeniedError(
            f"Model '{model}' is not granted by the capability bag.",
            grant_kind=GrantKind.MODEL,
            resource=model,
        )

    def with_capability_bag(
        self, bag: Optional["CapabilityBag"]
    ) -> "AbstractSecurityManager":
        """Return a manager that enforces bag while preserving this manager's policy.

        Concrete managers own the copy: egress allowlists, validation patterns,
        and sandboxing must survive. The default raises ConfigurationError so
        unknown manager types never silently degrade to permit-all.
        """

        raise ConfigurationError(
            f"{type(self).__name__} does not implement with_capability_bag; "
            "cannot derive a child security manager without dropping policy."
        )
