# <NOT_REVIEWED>
"""
Abstract interface for a Security Manager: the contract for components that
sandbox code execution and validate potentially malicious input on behalf of
an agent.
"""

import abc
import importlib.util
import inspect
import math
import sys
from typing import TYPE_CHECKING, Any, Literal, Mapping, Optional, cast

from pydantic import BaseModel, SecretBytes, SecretStr
from pydantic_core import to_jsonable_python

from fairlib.core.capability_bag import bag_to_wire
from fairlib.core.errors import (
    CapabilityDeniedError,
    ConfigurationError,
    GrantKind,
    SandboxUnavailableError,
    ToolInputValidationError,
    ToolInvocationError,
)
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.sandbox import (
    BOUNDED_TOOL_ENTRY_POINT,
    CODE_RUN_ENTRY_POINT,
    BoundedDispatch,
    BoundedResult,
    ComputeBounds,
    DeniedGrant,
    IsolationLevel,
    JsonValue,
    PathGrants,
    code_run_result,
    is_json_value,
    is_plain_name,
    isolation_satisfies,
    names_missing_module,
)
from fairlib.core.security_context import _bag_of
from fairlib.core.tool_declarations import declares_network_reach
from fairlib.core.tool_input_schema import input_wire_dump
from fairlib.core.types import ToolCallContext, ToolOutput

if TYPE_CHECKING:
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.event_bus import AgentEventBus


_DECLARED_TEXT_CHARS = 200
"""Characters of a tool's own declaration quoted in a refusal of it."""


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

        The executor asks this before every dispatch and hands a non-None
        answer to arun_tool_bounded. It holds the answer against the tool's
        isolation declaration first, so an override cannot answer a declared
        level away: None for a tool that declares IsolationLevel.ISOLATED,
        or a required level that does not satisfy the declaration, is
        refused with SandboxUnavailableError. The answer is a
        BoundedDispatch: the effective bounds and the isolation level the
        run requires, one decision, so a tool that declares
        IsolationLevel.ISOLATED is answered with a dispatch even when every
        bound is 0. A tool that declares IsolationLevel.BOUNDED or is named
        under limits.compute.tools runs in a child only when the resulting
        bounds are not all zero. The policy itself is ComputeBounds.for_tool,
        applied to the settings, so every manager answers alike. A manager
        that adds programmatic bounds (BasicSecurityManager's
        compute_bounds= and bounded_tools=) passes them to that same policy.
        A non-None answer from a manager whose arun_bounded is the default
        here ends in SandboxUnavailableError at dispatch: configured bounds
        are never enforced in-process.

        A tool that reaches the network is refused with ConfigurationError
        rather than run in a child: the child's manager holds no egress
        allowlist, so a host checked there would be held to the bag alone. A
        capability bag this manager holds travels with the dispatch, as
        dispatch_bounds says.

        tool_name is the name the registry dispatches the tool under, which
        the executor passes; an override keys its policy on it, because a
        tool's own name can differ from its registered name at dispatch
        time. None reads the tool's own name.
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
        none. The executables and
        path_grants fields of an isolated tool request (see
        bounded_tool_request) are resolved and granted by fairlib's runner
        before the child starts; a manager that runs the request itself
        grants those programs and paths, under the same intersection with
        its capability bag, or refuses the run with ConfigurationError before
        any child starts.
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

        The mechanism behind a tool's isolation declaration, called by the
        executor with the BoundedDispatch compute_bounds_for answered: the
        run is held to its bounds and must reach its required level, and a
        result that reports a weaker level is refused. The tool
        is rebuilt in the child from its class and bounded_construction(),
        the validated input and context's run_id and call_id cross as JSON, so
        the tool's body reads the ids this dispatch holds, and what comes back is
        validated through the tool's own output_schema and returned as the
        ToolOutput the executor renders like any other. It is built on
        arun_bounded, so a manager whose arun_bounded is the default here
        raises SandboxUnavailableError: configured bounds are never
        enforced in-process.

        The capability bag this manager holds crosses with the request, and
        the child binds a manager built from that bag alone around acall, so
        a grant the tool checks there is checked against the same bag. A
        denial the child reports is a CapabilityDeniedError here only when
        this manager's own bag denies that resource; any other report is a
        plain tool failure, so a child cannot forge an audited denial.

        Refused with ConfigurationError before any child starts: a dispatch
        that is not a BoundedDispatch; a tool whose class is defined in
        __main__, nested inside another definition, in a module no clean
        interpreter can import (the child runs with -I, so the class must
        live in an installed package), or whose class path does not resolve
        back to the very class the registered tool is; a constructor
        parameter that bounded_construction() does not supply, a
        construction key the constructor does not take, or a construction
        value that is not JSON; an executables declaration that is not a
        tuple of bare program names; and a path_grants declaration that is
        not a PathGrants.

        An isolated dispatch is also refused before any child starts when a
        declared path does not exist, now passes a link, or is one an
        isolated child is never granted; when a declared program name does
        not resolve to a program the child may be granted (the runner
        resolves and grants each declared program before the child starts);
        when a write grant holds, or lies inside, anything the child starts
        from or a declared program's lookup reads (the interpreter and its
        environment file, its library directories, fairlib's package, the
        worker, the task scope launcher, each declared program and every
        link on the way); when a granted path is reached through a link that
        a path of its bag or a write grant holds; when a write grant is, or
        holds, the temp directory the child's work directory is made in; or
        when an interpreter name (python3, python) needs a script while the
        work directory's mount executes nothing.

        In the child, current_isolation() reads the dispatch's level only
        under fairlib's bounded worker, which binds it once the child's own
        confinement at that level took. A manager whose arun_bounded runs
        the child without that worker leaves it None, and a tool that
        requires a level there, as ShellTool does, refuses.

        Raises:
            ToolInvocationError: What the tool raised in the child, with its
                kind when the child reported one, or an output the
                output_schema refuses.
            CapabilityDeniedError: The child reported a denied grant that
                this manager's own bag denies as well.
            ResourceBoundExceededError: A bound stopped the run.
            SandboxWorkerError: The child failed outside the tool.
            SandboxUnavailableError: This manager or this host does not
                reach the dispatch's required level, a task bound has no
                user systemd session to hold it, or the result reports a
                level that does not satisfy the required one.
            ConfigurationError: This manager's bag answer is refused (a read
                that raises, or an answer that is not a CapabilityBag), the
                tool cannot be rebuilt in a child, its executables or
                path_grants declaration is malformed, or an isolated
                dispatch carries a bag that grants a path that does not
                exist, declares a program that does not resolve to one the
                child may be granted, may write what a child starts from
                or a declared program's lookup reads, grants a path
                through a link that a path of its bag or a write grant
                holds, may write the temp directory the child's work
                directory is made in, or declares an interpreter name that
                needs a script while the work directory's mount executes
                nothing.

        tool_name is the name the registry dispatches the tool under; it
        names the run on its event and in its texts. None reads the tool's
        own name.
        """
        if type(dispatch) is not BoundedDispatch:
            raise ConfigurationError(
                "arun_tool_bounded takes the BoundedDispatch compute_bounds_for "
                f"answered, not a {type_name(dispatch)}."
            )
        name = _tool_name_of(tool, tool_name)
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


_MAIN_MODULE = "__main__"
_REFUSAL_TEXT_CHARS = 200


_CODE_LANGUAGES = ("python",)


def require_reached_level(
    manager: AbstractSecurityManager, result: object, required: IsolationLevel
) -> BoundedResult:
    """Return result when the level it reports satisfies required; refuse it otherwise.

    The check after a run of run_bounded or arun_bounded. A manager's
    override of either can answer at a weaker level than it was asked for,
    so every caller that runs compute of its own through them passes the
    result here, as sandbox_code_execution, asandbox_code_execution and
    arun_tool_bounded do: a weaker run is never passed off as the one
    required. manager is the one that ran it; the refusal carries the
    levels it reaches.

    Raises:
        ConfigurationError: required is not an IsolationLevel.
        SandboxUnavailableError: result is not a BoundedResult, or the
            level it reports is not an IsolationLevel or does not satisfy
            required.
    """
    if type(required) is not IsolationLevel:
        raise ConfigurationError(
            f"required must be an IsolationLevel, not a {type_name(required)}."
        )
    level = getattr(result, "isolation", None)
    if (
        type(result) is not BoundedResult
        or type(level) is not IsolationLevel
        or not isolation_satisfies(level, required)
    ):
        reported = level.value if type(level) is IsolationLevel else type_name(level)
        raise SandboxUnavailableError(
            f"{type_name(manager)} was asked for a run at the "
            f"{required.value} level and answered one at {reported}; the "
            "result is refused rather than taken for the level required.",
            required=required,
            available=manager.available_levels(),
        )
    return result


def code_run_arguments(
    code: object, *, language: object = "python", bindings: object = None
) -> dict[str, JsonValue]:
    """Return the arguments the code-run entry point takes, or refuse before any spawn.

    The one check of what sandbox_code_execution accepts: code is a str,
    the language is python, and the bindings are a mapping of identifiers
    that do not start with two underscores to plain JSON values.
    """
    if type(language) is not str:
        raise ConfigurationError(
            f"The language must be a str, not a {type_name(language)}."
        )
    if language not in _CODE_LANGUAGES:
        raise ConfigurationError(
            f"sandbox_code_execution runs python only, not {bounded(repr(language), 80)}."
        )
    if type(code) is not str:
        raise ConfigurationError(
            f"The code to run must be a str, not a {type_name(code)}."
        )
    names: dict[str, JsonValue] = {}
    if bindings is not None:
        if not isinstance(bindings, Mapping):
            raise ConfigurationError(
                "bindings must be a mapping of names to JSON values, not a "
                f"{type_name(bindings)}."
            )
        for name, value in bindings.items():
            if type(name) is not str:
                raise ConfigurationError(
                    f"A binding name must be a str, not a {type_name(name)}."
                )
            if not name.isidentifier() or name.startswith("__"):
                raise ConfigurationError(
                    f"The binding name {bounded(repr(name), 80)} is not an identifier "
                    "the code can read as a global."
                )
            if not is_json_value(value):
                raise ConfigurationError(
                    f"The binding {bounded(repr(name), 80)} is not plain JSON data."
                )
            names[name] = value
    return {"code": code, "bindings": names}


def _tool_name_of(tool: "AbstractTool", tool_name: Optional[str] = None) -> str:
    """Return the name a dispatch of tool is keyed by.

    The name the registry dispatches under wins when the caller passes it,
    so the limits.compute.tools entry an adopter wrote for a registered
    name is the one that applies; otherwise the tool's own name is read,
    and a name that is not an exact str is refused rather than replaced.
    """
    if tool_name is not None:
        if type(tool_name) is not str:
            raise ConfigurationError(
                f"tool_name must be a str or None, not a {type_name(tool_name)}."
            )
        return tool_name
    name = getattr(tool, "name", None)
    if type(name) is not str:
        raise ConfigurationError(
            f"A tool's name must be a str; {type_name(tool, 'tool')} has a "
            f"{type_name(name)}."
        )
    return name


def dispatch_bounds(
    tool: "AbstractTool",
    *,
    tool_name: Optional[str] = None,
    ceiling: Optional[ComputeBounds] = None,
    named: Optional[Mapping[str, ComputeBounds]] = None,
) -> Optional[BoundedDispatch]:
    """Return how one dispatch of tool runs, or None for in-process.

    The policy every manager applies (ComputeBounds.for_tool on the tool's
    declaration and name, under the ceiling and the named map, answering
    the bounds and the required level together), with one refusal: a tool
    that reaches the network is refused with ConfigurationError naming the
    fix rather than run in a child, because the child's manager holds no
    egress allowlist, so a host checked there would be held to the bag
    alone. A tool that runs in-process by the policy is never refused.

    A capability bag is not a reason to refuse. The manager's bag travels
    with the request, and the child binds a manager built from that bag
    alone around acall, so a path grant a tool checks there (the rooted
    file tools check every path) is checked against the same bag. At
    IsolationLevel.ISOLATED the tool's path_grants are kernel rules in the
    child: with no bag the declaration alone, under a bag the intersection
    of the declaration and the bag's path prefixes. A tool that declares
    none gets each bag prefix as a rule, read-only for a tool that does not
    declare SideEffect.MUTATING and read-write for one that does, and with
    no bag no path rule at all. A granted path that does not exist is
    refused with ConfigurationError before any child starts, because a rule
    needs an existing path. Those rules are the only paths an isolated tool
    reaches beyond the code it runs and its own working directory. Tool
    grants, the budget, the input scan and egress are decided in the parent
    before dispatch.

    tool_name is the name the registry dispatches the tool under, which the
    executor passes so the settings entry for a registered name is the one
    consulted; None reads the tool's own name.
    """
    tool_name = _tool_name_of(tool, tool_name)
    dispatch = ComputeBounds.for_tool(
        tool_name, getattr(tool, "isolation", None), ceiling=ceiling, named=named
    )
    if dispatch is None:
        return None
    if declares_network_reach(tool):
        raise ConfigurationError(
            f"Tool {tool_name!r} would run bounded but reaches the network, and the "
            "bounded child holds no egress allowlist to validate it against. A "
            "network tool runs in-process: do not declare an isolation level on "
            "it or name it under limits.compute.tools."
        )
    return dispatch


def bounded_tool_request(
    tool: "AbstractTool",
    tool_input: BaseModel,
    context: ToolCallContext,
    *,
    tool_name: Optional[str] = None,
    capability_bag: Optional["CapabilityBag"] = None,
) -> dict[str, JsonValue]:
    """Return the arguments the bounded-tool entry point takes, or refuse before any spawn.

    The refusals are the reach rules of a bounded child, applied to the
    tool's class instead of a function: an importable, module-level class
    in an installed package, rebuilt from JSON construction arguments that
    cover every required constructor parameter. A capability bag crosses
    as four sorted lists of its grants, already normalized in this
    process, so the child rebuilds the same bag without expanding a path
    again against its own home and working directory.

    When the tool declares host programs, the request also carries an
    executables entry: the list of the bare program names it declares,
    absent when it declares none. A declaration that is not a tuple of
    bare program names is refused here. When the tool declares path_grants,
    the request carries a path_grants entry, a mapping of read and write to
    the lists of its paths, absent when it declares none; a declaration
    that is not a PathGrants is refused here. The entry point takes
    neither argument: the backend resolves and grants them for an isolated
    dispatch and removes both entries before the entry point runs, as
    fairlib's runner does for every dispatch.

    The request's tool_input is the validated input's wire form: its wire
    dump (input_wire_dump: validation keys, a JSON text field as its text)
    with each leaf made a JSON value, which the child validates again with
    validate_tool_input, so validators run in the parent and in the child.
    A secret (SecretStr, SecretBytes) crosses as its value, since the child
    is the tool and receives it as the tool in this process would. A value
    JSON cannot carry (NaN, an infinity, an integer longer than
    sys.get_int_max_str_digits() digits, bytes that are not UTF-8 text) is
    refused with ToolInputValidationError naming its field before any
    child starts.

    The request's run_id and call_id are context's, beside tool_input and never
    inside it, so an input field of either name stays the tool's. The child
    builds its own context around them. A run id that is not a str and a call
    id that is neither a str nor None are refused here.
    """
    tool_name = _tool_name_of(tool, tool_name)
    run_id, call_id = context.run_id, context.call_id
    if type(run_id) is not str:
        raise ConfigurationError(
            f"Tool {tool_name!r}: a bounded run's run id is a str, not a "
            f"{type_name(run_id)}."
        )
    if call_id is not None and type(call_id) is not str:
        raise ConfigurationError(
            f"Tool {tool_name!r}: a bounded run's call id is a str or None, not a "
            f"{type_name(call_id)}."
        )
    cls = type(tool)
    try:
        module = getattr(cls, "__module__", None)
        qualname = getattr(cls, "__qualname__", None)
    except (
        Exception
    ) as exc:  # a class attribute that raises is the tool author's defect
        raise ConfigurationError(
            f"Tool {tool_name!r}: reading its class path raised "
            f"{exception_type_name(exc)}: {exception_text(exc)}"
        ) from exc
    if type(module) is not str or type(qualname) is not str:
        raise ConfigurationError(
            f"Tool {tool_name!r} has no importable class path, so it cannot run bounded."
        )
    if module == _MAIN_MODULE or module.startswith(_MAIN_MODULE + "."):
        raise ConfigurationError(
            f"Tool {tool_name!r} is defined in {_MAIN_MODULE}, which the bounded child "
            "cannot import. Move its class into an installed package."
        )
    if "." in qualname or "<" in qualname:
        raise ConfigurationError(
            f"Tool {tool_name!r} is defined inside another definition ({qualname}), "
            "which the bounded child cannot import. Make it a module-level class."
        )
    try:
        spec = importlib.util.find_spec(module)
    except Exception as exc:  # the parent packages' imports are the tool author's code
        if not names_missing_module(exc, module):
            raise ConfigurationError(
                f"The module of tool {tool_name!r} could not be looked up: "
                f"{exception_type_name(exc)}: {exception_text(exc)}"
            ) from exc
        spec = None
    if spec is None:
        raise ConfigurationError(
            f"The module {module} of tool {tool_name!r} cannot be found. A bounded "
            "tool's class must live in an installed package."
        )
    # The path must resolve back to this very class: the child imports by
    # name, so a class whose module attribute names another class would run
    # that other class under this tool's name and schemas.
    loaded = sys.modules.get(module)
    if loaded is None or getattr(loaded, qualname, None) is not cls:
        raise ConfigurationError(
            f"Tool {tool_name!r}: {module}:{qualname} does not name its class, so "
            "the bounded child would run something else. A bounded tool's class "
            "is the module-level class its own __module__ and __qualname__ name."
        )
    construction = tool.bounded_construction()
    if not isinstance(construction, Mapping):
        raise ConfigurationError(
            f"Tool {tool_name!r}: bounded_construction() must return a mapping of "
            f"str to JSON, not {type_name(construction)}."
        )
    arguments: dict[str, JsonValue] = {}
    for key, value in construction.items():
        if type(key) is not str or not is_json_value(value):
            raise ConfigurationError(
                f"Tool {tool_name!r}: bounded_construction() must return a mapping "
                f"of str to JSON; the entry {key!r} is not."
            )
        arguments[key] = value
    try:
        parameters = list(inspect.signature(cls.__init__).parameters.values())[1:]
    except (TypeError, ValueError):
        parameters = []
    if cls.__init__ is object.__init__:
        # object.__init__ advertises *args and **kwargs and accepts neither.
        parameters = []
    takes_any = any(p.kind is p.VAR_KEYWORD for p in parameters)
    accepted = {
        p.name
        for p in parameters
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    }
    for parameter in parameters:
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        if parameter.default is parameter.empty and parameter.name not in arguments:
            raise ConfigurationError(
                f"Tool {tool_name!r} takes a constructor parameter {parameter.name!r} "
                "that bounded_construction() does not supply; override it to return "
                "the arguments that rebuild this tool."
            )
    if not takes_any:
        for key in arguments:
            if key not in accepted:
                raise ConfigurationError(
                    f"Tool {tool_name!r}: bounded_construction() supplies {key!r}, "
                    "which its constructor does not take."
                )
    programs = _declared_executables(tool, tool_name)
    paths = _declared_path_grants(tool, tool_name)
    request: dict[str, JsonValue] = {
        "tool": f"{module}:{qualname}",
        "construction": arguments,
        "tool_input": _tool_input_wire(tool_input, tool_name),
        "run_id": run_id,
        "call_id": call_id,
    }
    if capability_bag is not None:
        request["capability_bag"] = bag_to_wire(capability_bag)
    if programs:
        request["executables"] = programs
    if paths.read or paths.write:
        request["path_grants"] = {"read": list(paths.read), "write": list(paths.write)}
    return request


def _tool_input_wire(tool_input: BaseModel, tool_name: str) -> JsonValue:
    """A validated tool input as the JSON the bounded child validates again (bounded_tool_request)."""
    try:
        dumped = input_wire_dump(tool_input)
    except ConfigurationError as exc:
        raise ToolInputValidationError(
            f"Tool {tool_name!r}: the input cannot be sent to its bounded child: "
            f"{exception_text(exc)}",
            tool_name=tool_name,
        ) from exc
    holder: dict[str, Any] = {}
    # Each entry: the path for a refusal, the dumped value, and where its
    # JSON value goes. The dump's containers are plain dicts and lists.
    pending: list[tuple[str, object, Any, Any]] = [("", dumped, holder, "root")]
    while pending:
        path, item, parent, slot = pending.pop()
        if type(item) is dict:
            made: dict[str, Any] = {}
            for key, child in item.items():
                text = _json_key_text(key)
                here = f"{path}.{text}" if path else text
                if text in made:
                    raise _key_collision(here, tool_name)
                # A placeholder claims the key now, so a later key that
                # writes the same text is refused before any value is read.
                made[text] = None
                pending.append((here, child, made, text))
            parent[slot] = made
        elif type(item) is list:
            items: list[Any] = [None] * len(item)
            for index, child in enumerate(item):
                pending.append(
                    (f"{path}.{index}" if path else str(index), child, items, index)
                )
            parent[slot] = items
        else:
            parent[slot] = _wire_leaf(item, path, tool_name)
    return cast(JsonValue, holder["root"])


def _key_collision(path: str, tool_name: str) -> ToolInputValidationError:
    """The refusal of a dict whose distinct keys JSON writes as one key."""
    return ToolInputValidationError(
        f"Tool {tool_name!r}: the input field {bounded(path, 80)!r} is written "
        "by two keys of one map that JSON writes as the same text, so an "
        "isolated dispatch cannot send the map to its child as it was "
        "validated.",
        tool_name=tool_name,
    )


def _json_key_text(key: object) -> str:
    """A dumped dict key (a JSON scalar) as the text JSON writes for it."""
    if type(key) is str:
        return key
    if key is None or type(key) is bool:
        return "null" if key is None else ("true" if key else "false")
    return repr(key)


def _wire_leaf(item: object, path: str, tool_name: str) -> JsonValue:
    """One leaf of a tool input's wire dump as a JSON value, or a refusal naming its field."""

    def refuse(what: str) -> ToolInputValidationError:
        field = repr(bounded(path, 80)) if path else "the input"
        return ToolInputValidationError(
            f"Tool {tool_name!r}: the input field {field} holds {what}, which an "
            "isolated dispatch cannot send to its child as JSON.",
            tool_name=tool_name,
        )

    if item is None or type(item) is bool:
        return cast(JsonValue, item)
    if exact_isinstance(item, (SecretStr, SecretBytes)):
        item = item.get_secret_value()  # type: ignore[union-attr]
        if exact_isinstance(item, bytes):
            try:
                return bytes.decode(item, "utf-8")  # type: ignore[arg-type]
            except UnicodeDecodeError as exc:
                raise refuse("secret bytes that are not UTF-8 text") from exc
    if exact_isinstance(item, str):
        return str.__str__(item)  # type: ignore[arg-type]
    if exact_isinstance(item, int) and not exact_isinstance(item, bool):
        number = int.__int__(item)  # type: ignore[arg-type]
        try:
            int.__repr__(number)
        except ValueError as exc:
            raise refuse(
                f"an integer longer than {sys.get_int_max_str_digits()} digits"
            ) from exc
        return number
    if exact_isinstance(item, float):
        real = float.__float__(item)  # type: ignore[arg-type]
        if not math.isfinite(real):
            raise refuse("a number that is not finite")
        return real
    if exact_isinstance(item, (bytes, bytearray)):
        try:
            return bytes.decode(bytes(item), "utf-8")  # type: ignore[arg-type]
        except UnicodeDecodeError as exc:
            raise refuse("bytes that are not UTF-8 text") from exc
    try:
        converted = to_jsonable_python(item)
    except Exception as exc:  # a leaf pydantic cannot write as JSON is refused typed
        raise refuse(f"a {type_name(item)} value") from exc
    if type(converted) is float and not math.isfinite(converted):
        raise refuse("a number that is not finite")
    if not is_json_value(converted):
        raise refuse(f"a {type_name(item)} value")
    return converted


def _program_names_refusal(
    value: object, sequence_types: tuple[type, ...] = (tuple,)
) -> Optional[str]:
    """Why value is not a sequence of bare program names, or None when it is one.

    value is held to one of sequence_types exactly, holding only names
    is_plain_name accepts: bare program names, which the backend looks up
    on its own search path, so a path is never a declaration. The text
    returned says what value must be,
    naming the first of sequence_types, and shows value by its repr only
    when it is exactly one of sequence_types holding only plain str; any
    other value is named by its type, since a subclass's repr may raise.
    Each caller puts its own subject in front of the text.
    """
    if type(value) not in sequence_types:
        shown = f"a {type_name(value)}"
    else:
        names = cast("tuple[object, ...] | list[object]", value)
        if all(is_plain_name(name) for name in names):
            return None
        shown = (
            bounded(repr(names), _DECLARED_TEXT_CHARS)
            if all(type(name) is str for name in names)
            else f"a {type_name(value)}"
        )
    return (
        f"must be a {sequence_types[0].__name__} of bare program names, never "
        f"paths, not {shown}. A program name holds no slash and is not empty, "
        "'.' or '..'."
    )


def _declared_executables(tool: "AbstractTool", tool_name: str) -> list[JsonValue]:
    """The host programs the tool declares, as the list the request carries.

    The backend resolves them, and only for an isolated dispatch; here the
    declaration is held to its shape, a tuple of bare program names.
    """
    try:
        declared = getattr(tool, "executables", ())
    except Exception as exc:  # an attribute that raises is the tool author's defect
        raise ConfigurationError(
            f"Tool {tool_name!r}: reading its executables raised "
            f"{exception_type_name(exc)}: {exception_text(exc)}"
        ) from exc
    refusal = _program_names_refusal(declared)
    if refusal is not None:
        raise ConfigurationError(f"Tool {tool_name!r}: executables {refusal}")
    return list(declared)


def _declared_path_grants(tool: "AbstractTool", tool_name: str) -> PathGrants:
    """The host paths the tool declares, read once for the request.

    The backend turns them into rules, and only for an isolated dispatch;
    here the declaration is held to its type, a PathGrants, and None grants
    nothing.
    """
    try:
        declared = tool.path_grants
    except Exception as exc:  # an attribute that raises is the tool author's defect
        raise ConfigurationError(
            f"Tool {tool_name!r}: reading its path_grants raised "
            f"{exception_type_name(exc)}: {exception_text(exc)}"
        ) from exc
    if declared is None:
        return PathGrants()
    if type(declared) is not PathGrants:
        raise ConfigurationError(
            f"Tool {tool_name!r}: path_grants must be a PathGrants, not a "
            f"{type_name(declared)}."
        )
    return declared


def _bag_denies(bag: "CapabilityBag", denied: DeniedGrant) -> bool:
    """Whether this process's own bag denies the grant a child reported denied."""
    resource = denied.resource
    if denied.grant_kind is GrantKind.PATH:
        return not bag.allows_path(resource)
    if denied.grant_kind is GrantKind.TOOL:
        return not bag.allows_tool(resource)
    if denied.grant_kind is GrantKind.MODEL:
        return not bag.allows_model(resource)
    host, separator, port = resource.rpartition(":")
    if (
        not separator
        or not host
        or not (port.isascii() and port.isdigit() and len(port) <= 5)
    ):
        return False
    return not bag.allows_host(host.strip("[]"), int(port))


def bounded_tool_output(
    tool: "AbstractTool",
    result: BoundedResult,
    *,
    tool_name: Optional[str] = None,
    capability_bag: Optional["CapabilityBag"] = None,
) -> "ToolOutput":
    """Return the ToolOutput a bounded child produced for tool, or raise what it raised.

    A capability denial the child reports is believed only when
    capability_bag, the bag of the manager that dispatched the run, denies
    the same resource: it is then a CapabilityDeniedError, which the
    executor audits as it audits a denial in-process. Any other report of
    the capability-denied kind is a plain tool failure of the unknown
    kind, so a child cannot forge an audited denial.
    """
    tool_name = _tool_name_of(tool, tool_name)
    raised = result.raised
    if raised is not None:
        denied = raised.denied
        if (
            denied is not None
            and capability_bag is not None
            and _bag_denies(capability_bag, denied)
        ):
            axis = denied.grant_kind.value
            raise CapabilityDeniedError(
                f"{axis.capitalize()} '{denied.resource}' is not granted by the "
                f"capability bag; tool {tool_name!r} was denied it in its "
                f"{result.isolation.value} child.",
                grant_kind=denied.grant_kind,
                resource=denied.resource,
            )
        kind = ToolInvocationError.Kind.UNKNOWN
        if raised.kind is not None:
            for member in ToolInvocationError.Kind:
                if member.value == raised.kind:
                    kind = member
                    break
        if kind is ToolInvocationError.Kind.CAPABILITY_DENIED:
            kind = ToolInvocationError.Kind.UNKNOWN
        raise ToolInvocationError(
            raised.text, tool_name=tool_name, kind=kind, raw_output=raised.type_name
        )
    schema = getattr(tool, "output_schema", None)
    validate = getattr(schema, "model_validate", None)
    if not callable(validate):
        raise ConfigurationError(
            f"Tool {tool_name!r} declares no output_schema to validate its bounded "
            "output with."
        )
    try:
        output = validate(result.value)
    except Exception as exc:
        raise ToolInvocationError(
            f"Tool {tool_name!r} returned from its bounded child a value its "
            f"output_schema refuses: {exception_text(exc)}",
            tool_name=tool_name,
            raw_output=bounded(repr(result.value), _REFUSAL_TEXT_CHARS),
        ) from exc
    if not isinstance(output, ToolOutput):
        raise ToolInvocationError(
            f"Tool {tool_name!r} declares an output_schema that is not a ToolOutput; "
            f"its bounded output validated to {type_name(output)}.",
            tool_name=tool_name,
        )
    return output
