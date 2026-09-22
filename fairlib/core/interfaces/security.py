"""
Abstract interface for a Security Manager: the contract for components that
sandbox code execution and validate potentially malicious input on behalf of
an agent.
"""

import abc
from typing import TYPE_CHECKING, Any, Mapping, Optional

from fairlib.core.errors import SandboxUnavailableError
from fairlib.core.sandbox import BoundedResult, ComputeBounds, IsolationLevel, JsonValue

if TYPE_CHECKING:
    from fairlib.core.capability_bag import CapabilityBag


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

    def run_bounded(
        self,
        entry_point: str,
        arguments: Mapping[str, JsonValue],
        *,
        bounds: Optional[ComputeBounds] = None,
        required: IsolationLevel = IsolationLevel.BOUNDED,
    ) -> BoundedResult:
        """Run a registered entry point in a child process under resource bounds.

        The call blocks until the child has ended and returns what its
        entry point produced: a BoundedResult carrying the returned JSON
        value, or the exception the entry point raised inside the child. A
        refusal and a tripped bound raise instead of returning.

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
        from fairlib.core.errors import ConfigurationError

        raise ConfigurationError(
            f"{type(self).__name__} does not implement with_capability_bag; "
            "cannot derive a child security manager without dropping policy."
        )
