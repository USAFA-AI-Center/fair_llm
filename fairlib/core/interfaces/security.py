"""
Abstract interface for a Security Manager: the contract for components that
sandbox code execution and validate potentially malicious input on behalf of
an agent.
"""

import abc
import importlib.util
import inspect
import json
from typing import TYPE_CHECKING, Any, Mapping, Optional

from pydantic import BaseModel

from fairlib.core.errors import (
    ConfigurationError,
    SandboxUnavailableError,
    ToolInvocationError,
)
from fairlib.core.limits import bounded, exception_text, exception_type_name, type_name
from fairlib.core.sandbox import (
    BOUNDED_TOOL_ENTRY_POINT,
    BoundedResult,
    ComputeBounds,
    IsolationLevel,
    JsonValue,
)

if TYPE_CHECKING:
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.interfaces.tools import AbstractTool, ToolOutput


class AbstractSecurityManager(abc.ABC):
    """
    An abstract interface for a class that handles security-sensitive operations.

    A manager gives two guarantees. The first is bounded compute for
    fairlib's own code: run_bounded and arun_bounded run a registered entry
    point in a child process under a ComputeBounds. That is a resource
    bound, not isolation. A BOUNDED child runs as the same user with no
    isolation; it can read the user's files, SSH keys and .env; read the
    parent's environment through /proc/<ppid>/environ; open any socket,
    including a reachable docker.sock; signal or kill the agent; and escape
    the group kill by leaving the process group, with setpgid() or setsid().
    RLIMIT_CPU is per process, not per tree; the number of processes the
    child creates is not bounded; disk is not bounded, and the removal of the
    child's work directory after the kill is not time-bounded either. BOUNDED
    is for fairlib's own compute, never for model-written code. The second
    is sandboxed execution of model-written code through
    sandbox_code_execution, an isolated environment that cannot reach or
    harm the host. Alongside both, input validation inspects data from
    external sources (users, tools) so it is safe and conforms to the
    expected format.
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

    @abc.abstractmethod
    def sandbox_code_execution(self, code: str, language: str = "python") -> Any:
        """
        Synchronously executes a string of code in a sandboxed environment.

        Args:
            code: The code to execute.
            language: The programming language of the code (defaults to "python").

        Returns:
            The result of the execution: standard output, an error message, or
            a return value. Typed as Any.
        """
        ...

    @abc.abstractmethod
    async def asandbox_code_execution(self, code: str, language: str = "python") -> Any:
        """
        Asynchronously executes a string of code in a sandboxed environment.
        Preferred over sandbox_code_execution in asyncio applications.

        Args:
            code: The code to execute.
            language: The programming language of the code (defaults to "python").

        Returns:
            The result of the execution.
        """
        ...

    @abc.abstractmethod
    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        """
        Validates input data against a set of rules or a schema, such as a
        prompt-injection check, a type check, or a structural check.

        Args:
            input_data: The data to validate (a user prompt, tool arguments).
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
        network_egress declaration before dispatch; a tool that connects to an
        input-derived host must call it again inside acall with the actual
        runtime target. The default posture is permit-all until an allowlist
        is configured via allowed_egress.

        Returns None when the egress is allowed. Denial is signaled by raising
        EgressPolicyDeniedError (the executor relabels it with the dispatching
        tool's name), not by a return value.
        """
        return

    def requires_declared_egress(self) -> bool:
        """True when EXTERNAL tools must declare network_egress before dispatch."""
        return False

    def compute_bounds_for(self, tool: "AbstractTool") -> Optional[ComputeBounds]:
        """Return the bounds a dispatch of tool runs under, or None for in-process.

        The executor asks this before every dispatch. A tool runs bounded
        when it declares IsolationLevel.BOUNDED or is named under
        limits.compute.tools, and only when the resulting bounds are not
        all zero; the policy itself is ComputeBounds.for_tool, applied to
        the settings, so every manager answers alike. A manager that adds
        programmatic bounds (BasicSecurityManager's compute_bounds= and
        bounded_tools=) passes them to that same policy. A non-None answer
        from a manager whose arun_bounded is the default here ends in
        SandboxUnavailableError at dispatch: configured bounds are never
        enforced in-process.
        """
        return ComputeBounds.for_tool(tool.name, getattr(tool, "isolation", None))

    def run_bounded(
        self,
        entry_point: str,
        arguments: Mapping[str, JsonValue],
        *,
        bounds: Optional[ComputeBounds] = None,
        required: IsolationLevel = IsolationLevel.BOUNDED,
    ) -> BoundedResult:
        """Run a registered entry point in a child process under resource bounds.

        The direct path for compute that is not a tool, and the primitive
        arun_tool_bounded is built on; a tool never calls it, because the
        executor runs a tool bounded from its isolation declaration. The
        call blocks until the child has ended and returns what its entry
        point produced: a BoundedResult carrying the returned JSON value,
        or the exception the entry point raised inside the child. A refusal
        and a tripped bound raise instead of returning.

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

        No tool name is a parameter here: the dispatch boundary relabels an
        error with the dispatching tool's name, as validate_network_egress
        already says.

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
    ) -> BoundedResult:
        """Run a registered entry point in a child process without blocking the loop.

        The asynchronous form of run_bounded, with the same parameters,
        return value and errors. The synchronous core runs on a worker
        thread, and a cancelled await stops the child. The default
        implementation always raises SandboxUnavailableError; it never
        degrades to an in-process call.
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
        bounds: ComputeBounds,
    ) -> "ToolOutput":
        """Run one dispatch of tool inside the bounded child and return its output.

        The mechanism behind a tool's isolation declaration, called by the
        executor once compute_bounds_for has answered with bounds. The tool
        is rebuilt in the child from its class and bounded_construction(),
        the validated input crosses as JSON, and what comes back is
        validated through the tool's own output_schema and returned as the
        ToolOutput the executor renders like any other. It is built on
        arun_bounded, so a manager whose arun_bounded is the default here
        raises SandboxUnavailableError: configured bounds are never
        enforced in-process.

        Refused with ConfigurationError before any child starts: a tool
        whose class is defined in __main__, nested inside another
        definition, or in a module no clean interpreter can import (the
        child runs with -I, so the class must live in an installed
        package); a constructor parameter that bounded_construction() does
        not supply; a construction value that is not JSON.

        Raises:
            ToolInvocationError: What the tool raised in the child, with its
                kind when the child reported one, or an output the
                output_schema refuses.
            ResourceBoundExceededError: A bound stopped the run.
            SandboxWorkerError: The child failed outside the tool.
            SandboxUnavailableError: This manager runs nothing bounded.
            ConfigurationError: The tool cannot be rebuilt in a child.
        """
        request = bounded_tool_request(tool, tool_input)
        result = await self.arun_bounded(
            BOUNDED_TOOL_ENTRY_POINT, request, bounds=bounds
        )
        return bounded_tool_output(tool, result)

    def get_capability_bag(self) -> Optional["CapabilityBag"]:
        """Return the attached capability bag, or None when grants are not enforced."""
        return None

    def set_capability_bag(self, bag: Optional["CapabilityBag"]) -> None:
        """Attach or clear the capability bag. Default: ignore (no bag support)."""
        return

    def check_tool_capability(
        self, tool_name: str, required_capability: Optional[str] = None
    ) -> None:
        """Raise CapabilityDeniedError when the tool is not granted. Default: permit."""
        return

    def check_path_capability(self, path: str) -> None:
        """Raise CapabilityDeniedError when the path is not granted. Default: permit."""
        return

    def check_host_capability(self, host: str, port: int) -> None:
        """Raise CapabilityDeniedError when the host is not granted. Default: permit."""
        return

    def check_model_capability(self, model: str) -> None:
        """Raise CapabilityDeniedError when the model is not granted. Default: permit."""
        return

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


def _tool_name_of(tool: "AbstractTool") -> str:
    name = getattr(tool, "name", None)
    return name if type(name) is str else type_name(tool, "tool")


def _names_missing_module(exc: BaseException, module: str) -> bool:
    missing = getattr(exc, "name", None)
    return type(missing) is str and (
        module == missing or module.startswith(missing + ".")
    )


def bounded_tool_request(
    tool: "AbstractTool", tool_input: BaseModel
) -> dict[str, JsonValue]:
    """Return the arguments the bounded-tool entry point takes, or refuse before any spawn.

    The refusals are the reach rules of a bounded child, applied to the
    tool's class instead of a function: an importable, module-level class
    in an installed package, rebuilt from JSON construction arguments that
    cover every required constructor parameter.
    """
    tool_name = _tool_name_of(tool)
    cls = type(tool)
    module = getattr(cls, "__module__", None)
    qualname = getattr(cls, "__qualname__", None)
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
        if not _names_missing_module(exc, module):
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
    construction = tool.bounded_construction()
    if not isinstance(construction, Mapping) or not all(
        type(key) is str for key in construction
    ):
        raise ConfigurationError(
            f"Tool {tool_name!r}: bounded_construction() must return a mapping of "
            f"str to JSON, not {type_name(construction)}."
        )
    arguments: dict[str, JsonValue] = dict(construction)
    try:
        json.dumps(arguments, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            f"Tool {tool_name!r}: bounded_construction() returned a value that is "
            f"not JSON: {exception_text(exc)}"
        ) from exc
    try:
        parameters = list(inspect.signature(cls.__init__).parameters.values())[1:]
    except (TypeError, ValueError):
        parameters = []
    for parameter in parameters:
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        if parameter.default is parameter.empty and parameter.name not in arguments:
            raise ConfigurationError(
                f"Tool {tool_name!r} takes a constructor parameter {parameter.name!r} "
                "that bounded_construction() does not supply; override it to return "
                "the arguments that rebuild this tool."
            )
    return {
        "tool": f"{module}:{qualname}",
        "construction": arguments,
        "tool_input": tool_input.model_dump(mode="json"),
    }


def bounded_tool_output(tool: "AbstractTool", result: BoundedResult) -> "ToolOutput":
    """Return the ToolOutput a bounded child produced for tool, or raise what it raised."""
    tool_name = _tool_name_of(tool)
    raised = result.raised
    if raised is not None:
        kind = ToolInvocationError.Kind.UNKNOWN
        if raised.kind is not None:
            for member in ToolInvocationError.Kind:
                if member.value == raised.kind:
                    kind = member
                    break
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
    from fairlib.core.interfaces.tools import ToolOutput

    if not isinstance(output, ToolOutput):
        raise ToolInvocationError(
            f"Tool {tool_name!r} declares an output_schema that is not a ToolOutput; "
            f"its bounded output validated to {type_name(output)}.",
            tool_name=tool_name,
        )
    return output
